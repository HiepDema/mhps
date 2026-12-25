"""Download a dataset, split it into train/val/test, and tokenize it for train.py.

    python scripts/prepare_data.py --dataset fineweb-edu --train-tokens 1000000000
    python scripts/prepare_data.py --dataset wikitext-103 --split 0.7 0.2 0.1

Writes <out-dir>/<dataset>/{train,val,test}.bin and meta.json. Tokens are
GPT-2 BPE ids stored as uint16, and every document is followed by
<|endoftext|>, as in nanoGPT.

Whole documents are assigned to the splits so that their token counts follow
--split (default 70/20/10): each document goes to the split furthest below its
target share, which is deterministic and exact up to one document.

    fineweb-edu   HuggingFaceFW/fineweb-edu (sample-10BT), streamed until the
                  train split reaches --train-tokens (val/test follow the ratio).
    wikitext-103  Salesforce/wikitext (wikitext-103-raw-v1), ~120M tokens. The
                  official train/validation/test articles are pooled and
                  re-split, so results are not comparable to published
                  WikiText-103 numbers.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import time
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

DATASETS = {
    "fineweb-edu": dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT"),
    "wikitext-103": dict(path="Salesforce/wikitext", name="wikitext-103-raw-v1"),
}
SPLITS = ("train", "val", "test")
BATCH_DOCS = 1024
_WIKITEXT_TITLE = re.compile(r"^ = [^=].* = $")  # " = Title = ", but not " = = Section = = "


class SplitWriter:
    """Tokenizes documents and assigns each one to train, val, or test.

    A document goes to the split with the largest deficit
    ``ratio * total_tokens - split_tokens``, so the token counts track the
    ratios throughout the stream.
    """

    def __init__(self, out: Path, encoding, ratios: tuple[float, float, float]) -> None:
        total = sum(ratios)
        self.ratios = {s: r / total for s, r in zip(SPLITS, ratios)}
        self.encoding = encoding
        self.files = {s: open(out / f"{s}.bin", "wb") for s in SPLITS}
        self.counts = dict.fromkeys(SPLITS, 0)

    def write(self, texts: list[str]) -> None:
        eot = self.encoding.eot_token
        chunks: dict[str, list[list[int]]] = {s: [] for s in SPLITS}
        for doc in self.encoding.encode_ordinary_batch(texts):
            doc.append(eot)
            total = sum(self.counts.values()) + len(doc)
            split = max(SPLITS, key=lambda s: self.ratios[s] * total - self.counts[s])
            self.counts[split] += len(doc)
            chunks[split].append(doc)
        for split, docs in chunks.items():
            if docs:
                np.fromiter(itertools.chain.from_iterable(docs), dtype=np.uint16).tofile(self.files[split])

    def close(self) -> None:
        for f in self.files.values():
            f.close()


def batched(items: Iterable[str], size: int) -> Iterator[list[str]]:
    it = iter(items)
    while batch := list(itertools.islice(it, size)):
        yield batch


def wikitext_documents(lines: Iterable[str]) -> Iterator[str]:
    """Groups WikiText rows (one line each) into articles, split at top-level titles."""
    doc: list[str] = []
    for line in lines:
        if _WIKITEXT_TITLE.match(line.rstrip("\n")) and any(s.strip() for s in doc):
            yield "".join(doc)
            doc = []
        doc.append(line)
    if any(s.strip() for s in doc):
        yield "".join(doc)


def fineweb_documents() -> Iterator[str]:
    from datasets import load_dataset

    for row in load_dataset(**DATASETS["fineweb-edu"], split="train", streaming=True):
        yield row["text"]


def wikitext_all_documents() -> Iterator[str]:
    from datasets import load_dataset

    for split in ("train", "validation", "test"):
        yield from wikitext_documents(load_dataset(**DATASETS["wikitext-103"], split=split)["text"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(DATASETS), default="fineweb-edu")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument(
        "--split", type=float, nargs=3, default=[0.7, 0.2, 0.1], metavar=("TRAIN", "VAL", "TEST"),
        help="token ratios of the splits (normalized to sum to 1)",
    )
    parser.add_argument("--train-tokens", type=int, default=1_000_000_000, help="stop once train has this many tokens (fineweb-edu)")
    args = parser.parse_args()
    if min(args.split) <= 0:
        parser.error("--split ratios must be positive")

    import tiktoken

    encoding = tiktoken.get_encoding("gpt2")
    assert encoding.n_vocab < 2**16, "token ids must fit in uint16"
    out = Path(args.out_dir) / args.dataset
    out.mkdir(parents=True, exist_ok=True)

    writer = SplitWriter(out, encoding, tuple(args.split))
    docs = fineweb_documents() if args.dataset == "fineweb-edu" else wikitext_all_documents()
    target = args.train_tokens if args.dataset == "fineweb-edu" else None
    start = time.time()
    for texts in batched(docs, BATCH_DOCS):
        writer.write(texts)
        c = writer.counts
        rate = sum(c.values()) / (time.time() - start)
        goal = f" / {target / 1e6:,.0f}M" if target else ""
        print(f"\rtrain {c['train'] / 1e6:,.1f}M{goal} | val {c['val'] / 1e6:,.1f}M | test {c['test'] / 1e6:,.1f}M tokens ({rate / 1e6:.2f}M tok/s)", end="")
        if target and c["train"] >= target:
            break
    print()
    writer.close()

    counts = writer.counts
    total = sum(counts.values())
    meta = {
        "dataset": args.dataset,
        "source": DATASETS[args.dataset],
        "tokenizer": "gpt2",
        "vocab_size": encoding.n_vocab,
        "eot_token": encoding.eot_token,
        "dtype": "uint16",
        "split_ratios": dict(zip(SPLITS, args.split)),
        "tokens": counts,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    shares = ", ".join(f"{s} {counts[s] / 1e6:,.1f}M ({counts[s] / total:.1%})" for s in SPLITS)
    print(f"wrote {out}: {shares}")


if __name__ == "__main__":
    main()
