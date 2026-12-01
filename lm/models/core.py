"""The recurrent core block: token-selection attention followed by a mixture-of-experts MLP.

Token selection (a small compressed sparse attention). Each query attends to
  1. a sliding window of the `window` most recent tokens (itself included),
  2. earlier chunks of pooled history: every eligible chunk during the dense warmup,
     afterwards the `index_topk` chunks chosen per query by a learned indexer, and
  3. a per-head attention sink: one learned logit whose value vector is zero.
A chunk pools `2 * chunk_size` tokens (its own chunk_size plus the previous chunk_size)
with a learned softmax, then gets one shared key/value vector. A chunk is eligible once
it lies entirely before the window, so the window and the chunks never overlap; up to
chunk_size - 1 tokens just before the window fall in neither.

Attention runs as one FlexAttention call over the concatenated keys [tokens | chunks].
A block mask (built once per shape) encodes the window and chunk eligibility, so the
window is block-sparse; the per-query selection is applied inside the kernel as a
score_mod that sets unselected chunks to -inf. The sink is folded in afterwards from
the returned log-sum-exp: with sink logit s, the real keys' total weight is
1 - sigmoid(s - lse).

The indexer is trained only by a KL loss toward the dense attention over chunks. Its
inputs are detached, so the loss does not flow into the trunk.

MoE. Sigmoid routing with top-k selection on (score + bias); the bias affects which
experts are picked, not the mixing weights. The bias is aux-free: it moves by a fixed
rate according to expert counts summed over the whole optimizer step (see end_of_step).
A per-sequence balance loss and a router z-loss are added to aux_loss. Routing is
dropless, and the shared expert always runs. Expert weights are stacked as
(n_experts, in, out). The selected experts run through torch._grouped_mm, so executed
FLOPs match the active-parameter count; in float32 on CUDA or under torch.compile, where
that kernel is unavailable, every expert runs and the routing weights zero the unselected ones.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import AuxRequest, create_block_mask, flex_attention

from .base import AdamWLinear, IndexerLinear
from .dense import RMSNorm, SharedKVAttention, SwiGLU, apply_rope

AUX_TERMS = ("index_kl", "balance", "z")
"""Order of the raw aux terms returned by CoreBlock and their weights in aux_weights."""

NEG = -1e9
"""Mask value for logits computed outside the attention kernel. Finite rather than -inf
so rows with no eligible entries stay finite."""

FLEX_KERNEL_OPTIONS = {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 2}
"""Autotuned block sizes exceed the shared memory of consumer GPUs with this mask."""

_flex_attention = torch.compile(flex_attention, dynamic=False)
"""Compiled here so the fused kernel runs even where the trainer's outer compile breaks
the graph; uncompiled flex_attention materializes the full score matrix."""

_create_block_mask = torch.compile(create_block_mask)


@torch._dynamo.disable
def _selected_attention(q, keys, values, score_mod, block_mask):
    """The selection score_mod runs through the compiled kernel from eager Python, not
    inlined into the trainer's whole-model graph: torch 2.11 inductor misreads the
    selection buffer the score_mod captures when the kernel is lowered inside that graph
    (output 48% off, gradient 2x in training; a layout assertion in eval). Casting or
    copying the buffer did not fix it reliably; the graph break does.
    test_sparse_attention_inside_a_compiled_graph_matches_eager guards this."""
    return _flex_attention(
        q, keys, values, score_mod=score_mod, block_mask=block_mask, enable_gqa=True,
        return_aux=AuxRequest(lse=True), kernel_options=FLEX_KERNEL_OPTIONS,
    )


@dataclass(frozen=True)
class SelectionConfig:
    n_heads: int
    head_dim: int
    chunk_size: int
    window: int
    index_topk: int
    index_heads: int
    index_dim: int
    index_loss_weight: float


@dataclass(frozen=True)
class MoEConfig:
    n_routed: int
    top_k: int
    expert_hidden: int
    n_shared: int
    shared_hidden: int
    bias_rate: float
    balance_weight: float
    z_weight: float


class MoEFFN(nn.Module):
    def __init__(self, d_model: int, cfg: MoEConfig):
        super().__init__()
        self.cfg = cfg
        self.router = AdamWLinear(d_model, cfg.n_routed, bias=False)
        self.w_gate_up = nn.Parameter(torch.randn(cfg.n_routed, d_model, 2 * cfg.expert_hidden) * 0.02)
        self.w_down = nn.Parameter(torch.randn(cfg.n_routed, cfg.expert_hidden, d_model) * 0.02)
        self.shared = nn.ModuleList(SwiGLU(d_model, cfg.shared_hidden) for _ in range(cfg.n_shared))
        self.register_buffer("bias", torch.zeros(cfg.n_routed))
        self.register_buffer("counts", torch.zeros(cfg.n_routed), persistent=False)

    def inactive_params(self) -> int:
        """Parameters of the routed experts a token does not touch."""
        per_expert = (self.w_gate_up.numel() + self.w_down.numel()) // self.cfg.n_routed
        return (self.cfg.n_routed - self.cfg.top_k) * per_expert

    def forward(self, x: torch.Tensor):
        """Returns the block output, the raw (balance, z) terms, and per-expert hit counts (n_routed,)."""
        b, t, d = x.shape
        flat = x.reshape(-1, d)
        with torch.autocast(flat.device.type, enabled=False):
            logits = self.router(flat.float())                          # (N, E); routing outside autocast (fp32/TF32)
        scores = torch.sigmoid(logits)
        topi = (scores.detach() + self.bias).topk(self.cfg.top_k, dim=-1).indices
        topw = scores.gather(-1, topi)
        topw = topw / topw.sum(-1, keepdim=True)
        hits = torch.zeros_like(scores).scatter(-1, topi, 1.0)          # (N, E), 0 or 1
        counts = hits.sum(0)

        if not torch.is_autocast_enabled(flat.device.type) and (flat.is_cuda or torch.compiler.is_compiling()):
            out = self._experts_dense(flat, topi, topw)
        else:
            out = self._experts_grouped(flat, topi, topw, counts)
        for s in self.shared:
            out = out + s(flat)
        return out.view(b, t, d), self._aux_loss(logits, scores, hits, b, t), counts.detach()

    def _aux_loss(self, logits, scores, hits, b, t):
        frac = hits.view(b, t, -1).sum(1) / (t * self.cfg.top_k)        # per sequence, sums to 1
        prob = (scores / scores.sum(-1, keepdim=True)).view(b, t, -1).mean(1)
        balance = self.cfg.n_routed * (frac * prob).sum(-1).mean()
        z = torch.logsumexp(logits, -1).pow(2).mean()
        return torch.stack([balance, z]).float()

    def _experts_grouped(self, flat, topi, topw, counts):
        """Sparse: sort the (token, expert) pairs by expert and run one grouped matmul per
        projection, so only the selected experts are computed. Runs in bf16 under autocast,
        else in the input dtype; on CUDA, and under torch.compile on any device, the kernel
        takes bf16 only. Every row must span a multiple of 16 bytes, so d_model and
        expert_hidden are multiples of 8."""
        n, k = topi.shape
        dt = torch.bfloat16 if torch.is_autocast_enabled(flat.device.type) else flat.dtype
        order = topi.reshape(-1).argsort(stable=True)
        tok = order // k
        weight = topw.reshape(-1)[order]
        offs = counts.cumsum(0).to(torch.int32)
        xs = flat.to(dt)[tok]
        gate, up = torch._grouped_mm(xs, self.w_gate_up.to(dt), offs=offs).chunk(2, dim=-1)
        hidden = F.silu(gate) * up * weight[:, None].to(dt)
        down = torch._grouped_mm(hidden, self.w_down.to(dt), offs=offs)
        return torch.zeros_like(flat).index_add_(0, tok, down.to(flat.dtype))

    def _experts_dense(self, flat, topi, topw):
        """Every expert for every token, unselected ones zeroed by the routing weight. Same
        result as the grouped path at n_routed / top_k times the routed FLOPs."""
        weights = topw.new_zeros(flat.size(0), self.cfg.n_routed).scatter(-1, topi, topw)
        gate, up = torch.einsum("nd,edh->enh", flat, self.w_gate_up).chunk(2, dim=-1)
        hidden = F.silu(gate) * up * weights.t().unsqueeze(-1).to(up.dtype)   # (E, N, h)
        return torch.einsum("enh,ehd->nd", hidden, self.w_down)

    @torch.no_grad()
    def end_of_step(self) -> None:
        load = self.counts / self.counts.sum().clamp_min(1.0)
        self.bias += self.cfg.bias_rate * torch.sign(1.0 / self.cfg.n_routed - load)
        self.counts.zero_()


_BLOCK_MASKS: dict = {}


def _block_mask(eligible: torch.Tensor, window: int, chunk_size: int):
    """Sliding window over the token keys plus `eligible` over the chunk keys. Depends only
    on the shape and the two sizes, so one mask per shape is shared by every core block
    and every batch size (the mask ignores the batch index)."""
    t, n = eligible.shape
    key = (t, window, chunk_size, str(eligible.device))
    if key not in _BLOCK_MASKS:
        def mask_mod(bi, hi, qi, ki):
            ch = (ki - t).clamp(0, n - 1)
            return torch.where(ki < t, (ki <= qi) & (qi - ki < window), eligible[qi, ch])

        build = _create_block_mask if eligible.is_cuda else create_block_mask
        _BLOCK_MASKS[key] = build(mask_mod, None, None, t, t + n, device=eligible.device)
    return _BLOCK_MASKS[key]


class SelectiveAttention(SharedKVAttention):
    def __init__(self, d_model: int, cfg: SelectionConfig):
        super().__init__(d_model, cfg.n_heads, cfg.head_dim)
        self.cfg = cfg
        self.sink = nn.Parameter(torch.zeros(cfg.n_heads))
        self.pool = AdamWLinear(d_model, 1, bias=False)
        self.pool_pos = nn.Parameter(torch.zeros(2 * cfg.chunk_size))
        self.ckv = nn.Linear(d_model, cfg.head_dim, bias=False)
        self.idx_q = IndexerLinear(d_model, cfg.index_heads * cfg.index_dim, bias=False)
        self.idx_k = IndexerLinear(d_model, cfg.index_heads * cfg.index_dim, bias=False)
        self.idx_w = IndexerLinear(d_model, cfg.index_heads, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, dense_selection: bool):
        b, t, _ = x.shape
        chunk, window = self.cfg.chunk_size, self.cfg.window
        assert t % chunk == 0, "LoopedTransformer pads the sequence to a multiple of chunk_size"
        n = t // chunk
        last = torch.arange(n, device=x.device) * chunk + chunk - 1           # last token of each chunk
        eligible = last[None, :] <= (torch.arange(t, device=x.device)[:, None] - window)   # (t, n)

        need_index = self.training or not dense_selection   # the KL needs it in training, selection outside warmup
        q, k, v = self.project(x, cos, sin)
        pooled, kc, vc = self._compress(x, cos[last], sin[last])
        index_logits = self._index_logits(x, pooled, eligible) if need_index else None
        score_mod = None if dense_selection else self._selection_score_mod(index_logits, t, n)
        block_mask = _block_mask(eligible, window, chunk)
        y = self._attend(q, torch.cat([k, kc], 2), torch.cat([v, vc], 2), score_mod, block_mask)
        kl = self._index_kl(q, kc, index_logits, eligible) if self.training else x.new_zeros((), dtype=torch.float32)
        return y, kl

    def _compress(self, x, cos_last, sin_last):
        """Pools tokens [j*c - c, j*c + c) into chunk j with a learned softmax (pads before
        position 0 are masked), then projects each chunk to one key/value vector keyed at
        the position of its last token."""
        b, t, _ = x.shape
        c = self.cfg.chunk_size
        n = t // c
        win = F.pad(x, (0, 0, c, 0)).unfold(1, 2 * c, c).transpose(-1, -2)              # (b, n, 2c, d)
        tok = torch.arange(n, device=x.device)[:, None] * c - c + torch.arange(2 * c, device=x.device)[None, :]
        pool_logits = (self.pool(win).squeeze(-1).float() + self.pool_pos).masked_fill((tok < 0)[None], NEG)
        pooled = (pool_logits.softmax(-1).to(x.dtype).unsqueeze(-1) * win).sum(-2)   # (b, n, d)
        vc = self.ckv(pooled).unsqueeze(1)                                             # (b, 1, n, hd)
        kc = apply_rope(self.k_norm(vc), cos_last, sin_last)
        return pooled, kc, vc

    def _index_logits(self, x, pooled, eligible):
        """Indexer scores for every (query, chunk), ineligible chunks at NEG. Inputs are
        detached: the indexer learns only from its KL loss."""
        b, t, _ = x.shape
        n = pooled.size(1)
        iq = self.idx_q(x.detach()).view(b, t, self.cfg.index_heads, self.cfg.index_dim)
        ik = self.idx_k(pooled.detach()).view(b, n, self.cfg.index_heads, self.cfg.index_dim)
        iw = self.idx_w(x.detach())
        s = F.relu(torch.einsum("bthd,bnhd->bthn", iq, ik))
        return torch.einsum("bth,bthn->btn", iw, s).float().masked_fill(~eligible, NEG)

    def _selection_score_mod(self, index_logits, t, n):
        topi = index_logits.topk(min(self.cfg.index_topk, n), dim=-1).indices   # short prompts have few chunks
        selected = torch.zeros_like(index_logits, dtype=torch.bool).scatter(2, topi, True)   # (b, t, n)

        def score_mod(score, bi, hi, qi, ki):
            ch = (ki - t).clamp(0, n - 1)
            return torch.where((ki < t) | selected[bi, qi, ch], score, float("-inf"))

        return score_mod

    def _attend(self, q, keys, values, score_mod, block_mask):
        if score_mod is not None and q.is_cuda:
            out, aux_out = _selected_attention(q, keys, values, score_mod, block_mask)
        else:
            attend = _flex_attention if q.is_cuda else flex_attention
            out, aux_out = attend(
                q, keys, values, score_mod=score_mod, block_mask=block_mask, enable_gqa=True,
                return_aux=AuxRequest(lse=True), kernel_options=FLEX_KERNEL_OPTIONS if q.is_cuda else None,
            )
        keep = 1.0 - torch.sigmoid(self.sink.float().view(1, -1, 1, 1) - aux_out.lse.unsqueeze(-1))
        return self.merge_heads(out * keep.to(out.dtype))

    def _index_kl(self, q, kc, index_logits, eligible):
        """KL(dense chunk attention, averaged over heads || indexer) over eligible chunks, in nats, unweighted."""
        with torch.no_grad():
            target = torch.einsum("bhtd,bnd->bhtn", q.detach(), kc.squeeze(1).detach()).float() * self.head_dim ** -0.5
            target = target.masked_fill(~eligible[None, None], NEG).softmax(-1).mean(1)   # (b, t, n)
        log_q = index_logits.log_softmax(-1)
        return (target * (torch.log(target.clamp_min(1e-12)) - log_q)).masked_fill(~eligible, 0.0).sum(-1).mean()


class CoreBlock(nn.Module):
    def __init__(self, d_model: int, attn: SelectionConfig, moe: MoEConfig):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = SelectiveAttention(d_model, attn)
        self.mlp_norm = RMSNorm(d_model)
        self.moe = MoEFFN(d_model, moe)
        weights = {"index_kl": attn.index_loss_weight, "balance": moe.balance_weight, "z": moe.z_weight}
        self.register_buffer("aux_weights", torch.tensor([weights[name] for name in AUX_TERMS], dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, dense_selection: bool):
        """Returns the new stream, the raw unweighted aux terms (AUX_TERMS order) as a (3,)
        float32 tensor, and per-expert hit counts. Weight them with `aux_weights`."""
        a, kl = self.attn(self.attn_norm(x), cos, sin, dense_selection)
        x = x + a
        m, moe_terms, counts = self.moe(self.mlp_norm(x))
        return x + m, torch.cat([kl.float().reshape(1), moe_terms]), counts

    def residual_weights(self) -> list[torch.Tensor]:
        """Weights of the residual branches' output projections; the model scales their
        init by depth."""
        return [self.attn.o.weight, self.moe.w_down, *(s.down.weight for s in self.moe.shared)]

    def end_of_step(self) -> None:
        self.moe.end_of_step()
