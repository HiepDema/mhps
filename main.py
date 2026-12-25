"""Main entry point: choose a configuration from the command line and build the model.

Examples:
    python main.py --model mhps --variant global --init distinct --transition t1
    python main.py --model mhps --variant global --transition t3 --t3-alpha dynamic
    python main.py --model mhps --variant local --init mlp_based --mixing identity --preset gpt2
    python main.py --model gpt2 --preset gpt2-medium
    python main.py --help

Training is not implemented yet: this builds the selected model, prints its
configuration and parameter counts (next to the matching GPT-2 baseline), and
runs one forward/backward pass on random tokens to check the configuration.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mhps import GPT2Config, MHPSConfig  # noqa: E402
from mhps.cli import add_model_args, build_model, config_from_args  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(parser)
    run = parser.add_argument_group("run")
    run.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--batch-size", type=int, default=2)
    run.add_argument("--seq-len", type=int, default=128)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    config = config_from_args(args)
    model = build_model(config).to(args.device)

    print(f"{type(model).__name__}")
    for key, value in asdict(config).items():
        print(f"  {key:<18} {value}")

    def count(m: torch.nn.Module) -> str:
        return f"{m.num_parameters() / 1e6:.1f}M total, {m.num_parameters(exclude_embeddings=True) / 1e6:.1f}M non-embedding"

    print(f"\nparameters: {count(model)}")
    if isinstance(config, MHPSConfig):
        with torch.device("meta"):
            baseline = build_model(GPT2Config.from_config(config))
        print(f"GPT-2 baseline with the same shared config: {count(baseline)}")

    ids = torch.randint(0, config.vocab_size, (args.batch_size, args.seq_len), device=args.device)
    out = model(ids, labels=ids)
    out.loss.backward()
    print(f"\nforward/backward OK: logits {tuple(out.logits.shape)}, loss {out.loss.item():.4f}")


if __name__ == "__main__":
    main()
