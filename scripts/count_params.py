"""Print parameter counts of the GPT-2 baseline and MHPS variants for each preset.

Models are built on the meta device, so no memory is allocated.

    python scripts/count_params.py --vocab-size 50257
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mhps import PRESETS, GPT2Config, GPT2Model, MHPSConfig, MHPSModel  # noqa: E402
from mhps.transitions import TRANSITIONS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, default=50257)
    parser.add_argument("--transition", choices=sorted(TRANSITIONS), default="identity")
    parser.add_argument("--mixing", default="identity")
    args = parser.parse_args()
    variants = TRANSITIONS[args.transition].variants

    print(f"{'preset':<13}{'model':<26}{'total':>11}{'non-embedding':>16}")
    for name, sizes in PRESETS.items():
        rows = [("GPT-2", lambda: GPT2Model(GPT2Config(vocab_size=args.vocab_size, **sizes)))]
        for variant in variants:
            for init in ("distinct", "mlp_based"):
                cfg = MHPSConfig(
                    vocab_size=args.vocab_size,
                    variant=variant,
                    init=init,
                    transition=args.transition,
                    mixing=args.mixing,
                    **sizes,
                )
                rows.append((f"MHPS-{variant[0].upper()} ({init})", lambda cfg=cfg: MHPSModel(cfg)))

        for label, build in rows:
            with torch.device("meta"):
                model = build()
            total = model.num_parameters() / 1e6
            non_emb = model.num_parameters(exclude_embeddings=True) / 1e6
            print(f"{name:<13}{label:<26}{total:>10.1f}M{non_emb:>15.1f}M")
        print()


if __name__ == "__main__":
    main()
