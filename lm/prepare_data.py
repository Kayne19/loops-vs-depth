"""Download and tokenize FineWeb-Edu into flat uint16 token files.

    uv run python -m lm.prepare_data --out data/fineweb-edu --train-tokens 4e9 --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9

Streams the sample-10BT config of FineWeb-Edu (about 10B GPT-2 tokens of web pages
filtered for educational value) at the revision given by --revision (default: the
latest) and tokenizes it with the GPT-2 BPE. Each document is prefixed with <|endoftext|> and assigned to train, val, or
test by a hash of its id, so a document is in exactly one split and the assignment
does not depend on streaming order. FineWeb-Edu has no official splits. Writes
train.bin, val.bin, test.bin, and meta.json with the revision, split rule, and
token and document counts.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset
from huggingface_hub import HfApi

HF_ID, HF_CONFIG = "HuggingFaceFW/fineweb-edu", "sample-10BT"
TOKENIZER = "gpt2"
SPLITS = ("train", "val", "test")
BATCH_DOCS = 1024


def assign_split(key: str, val_permille: int, test_permille: int) -> str:
    bucket = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little") % 1000
    if bucket < val_permille:
        return "val"
    if bucket < val_permille + test_permille:
        return "test"
    return "train"


def prepare(out: Path, train_tokens: int, val_permille: int, test_permille: int, revision: str | None) -> None:
    revision = revision or HfApi().dataset_info(HF_ID).sha
    enc = tiktoken.get_encoding(TOKENIZER)
    out.mkdir(parents=True, exist_ok=True)
    tokens: Counter[str] = Counter()
    docs: Counter[str] = Counter()
    files = {s: open(out / f"{s}.bin", "wb") for s in SPLITS}

    def write(texts: list[str], splits: list[str]) -> None:
        for ids, split in zip(enc.encode_ordinary_batch(texts, num_threads=16), splits):
            arr = np.array([enc.eot_token, *ids], dtype=np.uint16)
            arr.tofile(files[split])
            tokens[split] += len(arr)
            docs[split] += 1

    stream = load_dataset(HF_ID, HF_CONFIG, split="train", streaming=True, revision=revision)
    texts, splits = [], []
    for row in stream:
        texts.append(row["text"])
        splits.append(assign_split(row["id"], val_permille, test_permille))
        if len(texts) == BATCH_DOCS:
            write(texts, splits)
            texts, splits = [], []
            print(f"\rtrain tokens {tokens['train']:,}", end="", flush=True)
            if tokens["train"] >= train_tokens:
                break
    write(texts, splits)
    for f in files.values():
        f.close()

    meta = {
        "dataset": "fineweb-edu",
        "hf_id": HF_ID,
        "hf_config": HF_CONFIG,
        "hf_revision": revision,
        "license": "ODC-By 1.0",
        "tokenizer": TOKENIZER,
        "vocab_size": enc.n_vocab,
        "dtype": "uint16",
        "split_rule": f"blake2b(id) % 1000: <{val_permille} val, <{val_permille + test_permille} test, rest train",
        "tokens": dict(tokens),
        "documents": dict(docs),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("\n" + json.dumps(meta, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-tokens", type=lambda s: int(float(s)), required=True)
    p.add_argument("--val-permille", type=int, default=5)
    p.add_argument("--test-permille", type=int, default=5)
    p.add_argument("--revision", default=None, help="dataset commit to stream; default: the latest")
    a = p.parse_args()
    prepare(a.out, a.train_tokens, a.val_permille, a.test_permille, a.revision)


if __name__ == "__main__":
    main()
