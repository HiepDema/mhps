"""Compare training runs written by train.py.

    python scripts/compare_runs.py runs/gpt2-mini runs/mhps-mini-mlp-t3
    python scripts/compare_runs.py runs/* --plot runs/compare.png
    python scripts/compare_runs.py runs/a runs/b --step 2000   # unfinished runs, at the same step

Prints two tables:
    quality     parameters, tokens seen, train loss (mean of the last 10 logged
                steps), final val and test loss, perplexity, and next-token accuracy
    efficiency  FLOPs per token (forward / training step), training throughput,
                step time, achieved TFLOP/s, peak memory, inference latency
                and throughput
With --plot, also draws the validation loss against training tokens and
training FLOPs (needs matplotlib).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def describe(config: dict) -> str:
    # Runs from before --arch / --pos-emb have no such keys and are GPT-2 style.
    llama = (config.get("norm"), config.get("mlp"), config.get("pos_emb")) == ("rmsnorm", "swiglu", "rope")
    rope = " RoPE" if config.get("pos_emb") == "rope" and not llama else ""
    if config["class"] == "GPT2Config":
        return ("LLaMA" if llama else "GPT-2") + rope
    variant = "MHPS-G" if config["variant"] == "global" else "MHPS-L"
    desc = f"{variant} {config['init']} T={config['transition']}"
    if config["transition"] == "t3":
        desc += f" ({config['t3_alpha']})"
    if config["variant"] == "local":
        desc += f" M={config['mixing']}"
    if config.get("h0", "zero") != "zero":
        desc += f" H0={config['h0']}"
    if config.get("pos_targets"):
        desc += " PE=" + "".join(sorted(config["pos_targets"], key="hqkv".index)).upper()
    elif config.get("h0", "zero") != "zero" and not config.get("stream_pos", True):
        desc += " PE=H"
    return desc + rope + (" llama-style" if llama else "")


def load_run(run_dir: Path, max_step: int | None = None) -> dict:
    run = json.loads((run_dir / "run.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines() if line]
    if max_step is not None:  # as if every run had stopped at max_step (no test row unless it ended by then)
        rows = [r for r in rows if r["step"] <= max_step]
    run["evals"] = [r for r in rows if "val_loss" in r]
    run["train"] = [r for r in rows if "train_loss" in r]
    run["test"] = next((r for r in reversed(rows) if "test_loss" in r), {})
    run["name"] = run_dir.name
    return run


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def print_table(columns: list[tuple[str, int, str]], rows: list[list]) -> None:
    """``columns`` holds (title, width, format spec); the first column is left-aligned."""
    print("".join(f"{t:<{w}}" if i == 0 else f"{t:>{w}}" for i, (t, w, _) in enumerate(columns)))
    print("-" * sum(w for _, w, _ in columns))
    for row in rows:
        print("".join(
            f"{v:<{w}{f}}" if i == 0 else f"{v:>{w}{f}}" for i, ((_, w, f), v) in enumerate(zip(columns, row))
        ))
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--plot", type=Path, help="save validation-loss plots to this file")
    parser.add_argument(
        "--step", type=int,
        help="compare the runs at this training step (last evaluation at or before it), e.g. while they are still training",
    )
    args = parser.parse_args()
    runs = [load_run(d, args.step) for d in args.runs]
    nan = math.nan

    quality = []
    for run in runs:
        last, test = (run["evals"][-1] if run["evals"] else {}), run["test"]
        quality.append([
            f"{run['name']} ({describe(run['config'])})",
            run["parameters"] / 1e6, run["parameters_non_embedding"] / 1e6, last.get("tokens", 0) / 1e6,
            mean([r["train_loss"] for r in run["train"][-10:]]), last.get("val_loss", nan), last.get("val_ppl", nan), 100 * last.get("val_acc", nan),
            test.get("test_loss", nan), test.get("test_ppl", nan), 100 * test.get("test_acc", nan),
        ])
    print("Quality")
    print_table(
        [("run", max(len(r[0]) for r in quality) + 2, "s"), ("params M", 10, ".1f"), ("non-emb M", 11, ".1f"), ("tokens M", 10, ".0f"),
         ("train loss", 12, ".4f"), ("val loss", 10, ".4f"), ("val ppl", 9, ".2f"), ("val acc%", 10, ".2f"),
         ("test loss", 11, ".4f"), ("test ppl", 10, ".2f"), ("test acc%", 11, ".2f")],
        quality,
    )

    efficiency = []
    for run in runs:
        train = run["train"][1:] or run["train"]  # the first interval includes warmup/compilation
        evals = run["evals"]
        efficiency.append([
            run["name"],
            run["flops_per_token_forward"] / 1e9, run["flops_per_token_train"] / 1e9,
            mean([r["tok_per_s"] for r in train]), mean([r["step_ms"] for r in train]),
            mean([r["tflops"] for r in train]), max((r["peak_mem_gb"] for r in run["train"]), default=nan),
            mean([r["latency_ms"] for r in evals]), mean([r["infer_tok_per_s"] for r in evals]),
        ])
    print("Efficiency (FLOPs per token; throughput, step time, latency averaged over the run)")
    print_table(
        [("run", max(len(r[0]) for r in efficiency) + 2, "s"), ("GFLOP fwd", 11, ".3f"), ("GFLOP train", 13, ".3f"), ("train tok/s", 13, ",.0f"),
         ("ms/step", 10, ",.0f"), ("TFLOP/s", 9, ".2f"), ("mem GB", 8, ".1f"),
         ("latency ms", 12, ".1f"), ("infer tok/s", 13, ",.0f")],
        efficiency,
    )

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (by_tokens, by_flops) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for run in runs:
            evals = [e for e in run["evals"] if e["step"] > 0]
            label = f"{run['name']} ({describe(run['config'])})"
            losses = [e["val_loss"] for e in evals]
            by_tokens.plot([e["tokens"] / 1e6 for e in evals], losses, label=label)
            by_flops.plot([e["flops"] / 1e15 for e in evals], losses, label=label)
        by_tokens.set_xlabel("training tokens (M)")
        by_flops.set_xlabel("training compute (PFLOP)")
        by_tokens.set_ylabel("validation loss")
        for ax in (by_tokens, by_flops):
            ax.grid(alpha=0.3)
        by_tokens.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"saved {args.plot}")


if __name__ == "__main__":
    main()
