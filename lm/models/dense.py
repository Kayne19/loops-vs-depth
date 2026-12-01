"""Shared primitives (RMSNorm, RoPE, SwiGLU, shared-K/V attention) and the dense block
used for the prelude and coda. The core block in core.py builds on the same pieces.

Each dense block is pre-norm: RMSNorm -> attention -> residual, then RMSNorm -> SwiGLU
-> residual. Attention has n_heads query heads of head_dim each and one key/value vector
per token shared by all heads (K and V come from a single projection). The key is
RMS-normed and RoPE-rotated; the value is the shared vector unrotated. Queries are
RMS-normed and rotated. Prelude and coda blocks attend over the full causal context by
design; token selection lives only in the core.
"""

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    """Computes in float32 and casts back. torch's nn.RMSNorm keeps the input dtype,
    which under bf16 autocast loses precision in the normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight).to(dtype)


def rope_tables(max_seq_len: int, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotates channel pairs of x (..., seq, head_dim). cos and sin are (seq, head_dim/2)
    already aligned to x's seq axis, so callers can rotate at arbitrary positions."""
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    c, s = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class SwiGLU(nn.Module):
    """hidden is the inner width of the gate and up projections."""

    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class SharedKVAttention(nn.Module):
    """n_heads query heads of head_dim each, attending over one key/value vector per
    token. head_dim is per query head and also the size of that shared vector, so
    n_heads * head_dim need not equal d_model."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.q = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.kv = nn.Linear(d_model, head_dim, bias=False)
        self.o = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

    def project(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """Returns rotated queries (b, heads, t, hd), rotated keys and raw values (b, 1, t, hd)."""
        b, t, _ = x.shape
        q = apply_rope(self.q_norm(self.q(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)), cos, sin)
        v = self.kv(x).unsqueeze(1)
        k = apply_rope(self.k_norm(v), cos, sin)
        return q, k, v

    def merge_heads(self, y: torch.Tensor) -> torch.Tensor:
        """(b, heads, t, hd) -> output projection of (b, t, heads * hd)."""
        b, _, t, _ = y.shape
        return self.o(y.transpose(1, 2).reshape(b, t, self.n_heads * self.head_dim))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        q, k, v = self.project(x, cos, sin)
        return self.merge_heads(F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True))


class DenseBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, mlp_hidden: int):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = SharedKVAttention(d_model, n_heads, head_dim)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, mlp_hidden)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        return x + self.mlp(self.mlp_norm(x))

    def residual_weights(self) -> list[torch.Tensor]:
        """Weights of the residual branches' output projections; the model scales their
        init by depth."""
        return [self.attn.o.weight, self.mlp.down.weight]
