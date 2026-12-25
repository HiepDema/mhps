"""Train MHPS or the GPT-2 baseline on a tokenized dataset (see scripts/prepare_data.py).

Examples:
    python scripts/prepare_data.py --dataset fineweb-edu --train-tokens 1000000000
    python train.py --model gpt2 --preset gpt2-mini --out-dir runs/gpt2-mini
    python train.py --model mhps --preset gpt2-mini --init mlp_based --transition t3 --out-dir runs/mhps-mini-mlp-t3
    python scripts/compare_runs.py runs/gpt2-mini runs/mhps-mini-mlp-t3 --plot runs/compare.png

Runs that share the training arguments see the same batches in the same order
(--data-seed) and are evaluated on the same validation batches, so a
comparison only differs in the architecture. Model arguments are the ones of
main.py; with --resume they are read from the checkpoint instead.

Metrics (all written to <out-dir>/log.jsonl):
    every --log-interval steps   train loss, lr, grad norm, step time (ms),
                                 training throughput (tokens/s), achieved
                                 TFLOP/s, cumulative training FLOPs, peak memory
    every --eval-interval steps  val loss, perplexity, next-token accuracy,
                                 inference latency (ms for one forward pass on
                                 a single sequence of --seq-len tokens) and
                                 inference throughput (tokens/s at --batch-size)
    at the end                   the same quality metrics on test.bin
FLOPs per token are counted once with torch.utils.flop_counter (matmuls,
including attention) and stored in <out-dir>/run.json together with the run
description. The latest checkpoint is <out-dir>/ckpt.pt.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mhps import GPT2Config, MHPSConfig  # noqa: E402
from mhps.cli import add_model_args, build_model, config_from_args  # noqa: E402
from mhps.layers import HeadwiseLinear  # noqa: E402
from mhps.modeling import CausalLM  # noqa: E402

EVAL_SEED = 1234  # fixed, so every evaluation of every run uses the same batches
_CONFIGS = {"MHPSConfig": MHPSConfig, "GPT2Config": GPT2Config}


def add_train_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    train = parser.add_argument_group("training")
    train.add_argument("--data-dir", default="data/fineweb-edu", help="directory with train.bin, val.bin, test.bin")
    train.add_argument("--out-dir", required=True)
    train.add_argument("--seq-len", type=int, default=1024)
    train.add_argument("--batch-size", type=int, default=8, help="sequences per micro-batch")
    train.add_argument("--grad-accum", type=int, default=16, help="micro-batches per optimizer step")
    train.add_argument("--max-steps", type=int, default=7500)
    train.add_argument("--lr", type=float, default=6e-4, help="peak learning rate")
    train.add_argument("--min-lr", type=float, default=6e-5, help="learning rate at the end of the cosine decay")
    train.add_argument("--warmup-steps", type=int, default=500)
    train.add_argument("--weight-decay", type=float, default=0.1)
    train.add_argument("--beta1", type=float, default=0.9)
    train.add_argument("--beta2", type=float, default=0.95)
    train.add_argument("--grad-clip", type=float, default=1.0, help="0 disables clipping")
    train.add_argument("--eval-interval", type=int, default=250)
    train.add_argument("--eval-iters", type=int, default=50, help="validation micro-batches per evaluation")
    train.add_argument("--test-iters", type=int, default=200, help="test micro-batches in the final evaluation")
    train.add_argument("--bench-iters", type=int, default=10, help="timed forward passes per inference benchmark")
    train.add_argument("--log-interval", type=int, default=10)
    train.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], help="autocast dtype (default: bf16 on GPUs that support it)")
    train.add_argument("--compile", action="store_true", help="torch.compile the model")
    train.add_argument("--seed", type=int, default=0, help="seed of the model initialization")
    train.add_argument("--data-seed", type=int, default=0, help="seed of the batch order; keep it fixed across compared runs")
    train.add_argument("--resume", action="store_true", help="continue from <out-dir>/ckpt.pt")
    return parser


class TokenBatches:
    """Random windows of ``seq_len`` tokens from a flat uint16 token file."""

    def __init__(self, path: Path, batch_size: int, seq_len: int, seed: int) -> None:
        self.path = path
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.n_tokens = len(np.memmap(path, dtype=np.uint16, mode="r"))
        if self.n_tokens <= seq_len:
            raise ValueError(f"{path} has {self.n_tokens} tokens, fewer than seq_len={seq_len}")
        self.generator = torch.Generator().manual_seed(seed)

    def next(self, device: torch.device) -> Tensor:
        # Re-open the memmap for every batch so its pages do not accumulate in memory.
        tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        starts = torch.randint(self.n_tokens - self.seq_len + 1, (self.batch_size,), generator=self.generator)
        x = torch.from_numpy(np.stack([tokens[s : s + self.seq_len] for s in starts.tolist()]).astype(np.int64))
        if device.type == "cuda":
            return x.pin_memory().to(device, non_blocking=True)
        return x.to(device)


def lr_at(step: int, args: argparse.Namespace) -> float:
    """Linear warmup to ``lr``, then cosine decay to ``min_lr`` at ``max_steps``."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = min(1.0, (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps))
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (args.lr - args.min_lr)


def build_optimizer(model: nn.Module, args: argparse.Namespace, device: torch.device) -> torch.optim.AdamW:
    """AdamW with weight decay on Linear/HeadwiseLinear/Embedding weights only.

    Biases, LayerNorm gains (also the 2-D per-head ones), and the transitions'
    raw parameters (T2 gate bias, T3 alpha) are not decayed.
    """
    decay = {
        id(m.weight) for m in model.modules() if isinstance(m, (nn.Linear, HeadwiseLinear, nn.Embedding))
    }
    params = list(model.parameters())
    groups = [
        {"params": [p for p in params if id(p) in decay], "weight_decay": args.weight_decay},
        {"params": [p for p in params if id(p) not in decay], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups, lr=args.lr, betas=(args.beta1, args.beta2), fused=device.type == "cuda"
    )


@torch.no_grad()
def evaluate(model: nn.Module, path: Path, n_batches: int, args: argparse.Namespace, device: torch.device, autocast) -> dict:
    """Loss, perplexity, and next-token accuracy on fixed random windows of ``path``."""
    model.eval()
    batches = TokenBatches(path, args.batch_size, args.seq_len, EVAL_SEED)
    loss_sum, correct, count = 0.0, 0, 0
    for _ in range(n_batches):
        x = batches.next(device)
        with autocast():
            out = model(x, labels=x)
        targets = x[:, 1:]
        loss_sum += out.loss.item() * targets.numel()
        correct += (out.logits[:, :-1].argmax(dim=-1) == targets).sum().item()
        count += targets.numel()
    model.train()
    loss = loss_sum / count
    return {"loss": loss, "ppl": math.exp(loss), "acc": correct / count}


def measure_flops(model: CausalLM, seq_len: int, device: torch.device) -> tuple[int, int]:
    """FLOPs per token of a forward pass and of a training step (forward + backward).

    Counted by FlopCounterMode on one sequence of ``seq_len`` tokens. SDPA runs
    on the math backend here so that the attention matmuls are counted too.
    """
    x = torch.zeros(1, seq_len, dtype=torch.long, device=device)
    with sdpa_kernel(SDPBackend.MATH):
        with torch.no_grad(), FlopCounterMode(display=False) as forward:
            model(x)
        with FlopCounterMode(display=False) as step:
            model(x, labels=x).loss.backward()
    model.zero_grad(set_to_none=True)
    return forward.get_total_flops() // seq_len, step.get_total_flops() // seq_len


@torch.no_grad()
def benchmark_inference(model: nn.Module, args: argparse.Namespace, device: torch.device, autocast) -> dict:
    """Median latency (ms) of a forward pass on one sequence, and throughput (tokens/s) at ``batch_size``.

    The model has no KV cache, so the latency is also the cost of generating
    one token with a full context of ``seq_len`` tokens.
    """

    def median_seconds(batch_size: int) -> float:
        x = torch.zeros(batch_size, args.seq_len, dtype=torch.long, device=device)
        times = []
        for _ in range(args.bench_iters + 1):  # the first pass is a warmup
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            with autocast():
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - start)
        return statistics.median(times[1:])

    model.eval()
    latency = median_seconds(1)
    throughput = args.batch_size * args.seq_len / median_seconds(args.batch_size)
    model.train()
    return {"latency_ms": latency * 1e3, "infer_tok_per_s": throughput}


def save_checkpoint(path: Path, **state) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # never leave a half-written checkpoint behind


def config_to_dict(config) -> dict:
    return {"class": type(config).__name__, **asdict(config)}


def config_from_dict(d: dict):
    d = dict(d)
    return _CONFIGS[d.pop("class")](**d)


def main(argv: list[str] | None = None) -> float:
    """Trains a model and returns the final validation loss."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(parser)
    add_train_args(parser)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path, log_path = out_dir / "ckpt.pt", out_dir / "log.jsonl"
    device = torch.device(args.device)
    if args.dtype is None:
        args.dtype = "float32"
        if device.type == "cuda":
            args.dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    dtype = getattr(torch, args.dtype)

    def autocast():
        if dtype == torch.float32:
            return contextlib.nullcontext()
        return torch.autocast(device.type, dtype=dtype)

    ckpt = None
    if args.resume:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        config = config_from_dict(ckpt["config"])
    else:
        if log_path.exists():
            raise FileExistsError(f"{log_path} exists; pass --resume or choose another --out-dir")
        config = config_from_args(args)
    if args.seq_len > config.max_seq_len:
        raise ValueError(f"--seq-len {args.seq_len} exceeds the model's max_seq_len {config.max_seq_len}")
    meta_path = Path(args.data_dir) / "meta.json"
    if meta_path.exists():
        data_vocab = json.loads(meta_path.read_text())["vocab_size"]
        if data_vocab > config.vocab_size:
            raise ValueError(f"dataset vocab {data_vocab} does not fit the model's vocab_size {config.vocab_size}")

    torch.manual_seed(args.seed)
    model: CausalLM = build_model(config).to(device)
    optimizer = build_optimizer(model, args, device)
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    train_batches = TokenBatches(Path(args.data_dir) / "train.bin", args.batch_size, args.seq_len, args.data_seed)

    step, best_val = 0, float("inf")
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        train_batches.generator.set_state(ckpt["data_rng"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        print(f"resumed from {ckpt_path} at step {step}")
        del ckpt

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    n_params = model.num_parameters()
    n_params_non_emb = model.num_parameters(exclude_embeddings=True)
    flops_forward, flops_train = measure_flops(model, args.seq_len, device)  # per token
    flops_per_step = flops_train * tokens_per_step
    if step == 0:
        run = {
            "config": config_to_dict(config),
            "args": vars(args),
            "parameters": n_params,
            "parameters_non_embedding": n_params_non_emb,
            "tokens_per_step": tokens_per_step,
            "flops_per_token_forward": flops_forward,
            "flops_per_token_train": flops_train,
        }
        (out_dir / "run.json").write_text(json.dumps(run, indent=2))
    print(f"{type(model).__name__}: {n_params / 1e6:.1f}M parameters ({n_params_non_emb / 1e6:.1f}M non-embedding)")
    print(f"FLOPs/token: {flops_forward / 1e9:.3f} G forward, {flops_train / 1e9:.3f} G training step")
    print(
        f"{tokens_per_step:,} tokens/step x {args.max_steps:,} steps = {tokens_per_step * args.max_steps / 1e6:,.0f}M tokens "
        f"(train.bin has {train_batches.n_tokens / 1e6:,.0f}M); device {device}, {args.dtype}"
    )

    train_model = torch.compile(model) if args.compile else model
    log = open(log_path, "a")

    def write_log(**row) -> None:
        log.write(json.dumps(row) + "\n")
        log.flush()

    last_eval_step = step if args.resume else -1  # a resumed checkpoint was saved right after an evaluation

    def eval_and_save() -> float:
        nonlocal best_val, last_eval_step
        last_eval_step = step
        val = evaluate(train_model, Path(args.data_dir) / "val.bin", args.eval_iters, args, device, autocast)
        bench = benchmark_inference(train_model, args, device, autocast)
        best_val = min(best_val, val["loss"])
        write_log(
            step=step, tokens=step * tokens_per_step, flops=step * flops_per_step,
            val_loss=val["loss"], val_ppl=val["ppl"], val_acc=val["acc"], **bench,
        )
        print(
            f"step {step:>6} | val loss {val['loss']:.4f} | ppl {val['ppl']:.2f} | acc {val['acc']:.2%} | "
            f"latency {bench['latency_ms']:.1f} ms | inference {bench['infer_tok_per_s']:,.0f} tok/s"
        )
        save_checkpoint(
            ckpt_path,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(),
            data_rng=train_batches.generator.get_state(),
            step=step,
            best_val=best_val,
            config=config_to_dict(config),
            args=vars(args),
        )
        return val["loss"]

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    val_loss = float("nan")
    t0, t0_step = time.time(), step
    while step < args.max_steps:
        if step % args.eval_interval == 0 and step != last_eval_step:
            val_loss = eval_and_save()
            t0, t0_step = time.time(), step  # do not count evaluation in the throughput

        lr = lr_at(step, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        train_loss = 0.0
        for _ in range(args.grad_accum):
            x = train_batches.next(device)
            with autocast():
                loss = train_model(x, labels=x).loss / args.grad_accum
            scaler.scale(loss).backward()
            train_loss += loss.item()
        grad_norm = float("nan")
        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % args.log_interval == 0 or step == args.max_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.time() - t0
            step_s = elapsed / (step - t0_step)
            tok_s = tokens_per_step / step_s
            tflops = flops_per_step / step_s / 1e12
            mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            write_log(
                step=step, tokens=step * tokens_per_step, flops=step * flops_per_step, train_loss=train_loss,
                lr=lr, grad_norm=grad_norm, step_ms=step_s * 1e3, tok_per_s=tok_s, tflops=tflops, peak_mem_gb=mem,
            )
            print(
                f"step {step:>6} | loss {train_loss:.4f} | lr {lr:.2e} | grad norm {grad_norm:.2f} | "
                f"{step_s * 1e3:,.0f} ms/step | {tok_s:,.0f} tok/s | {tflops:.2f} TFLOP/s | {mem:.1f} GB"
            )
            t0, t0_step = time.time(), step

    if step != last_eval_step:
        val_loss = eval_and_save()
    test_path = Path(args.data_dir) / "test.bin"
    if test_path.exists():
        test = evaluate(train_model, test_path, args.test_iters, args, device, autocast)
        write_log(step=step, tokens=step * tokens_per_step, flops=step * flops_per_step,
                  test_loss=test["loss"], test_ppl=test["ppl"], test_acc=test["acc"])
        print(f"test: loss {test['loss']:.4f} | ppl {test['ppl']:.2f} | acc {test['acc']:.2%}")
    else:
        print(f"no {test_path}; skipping the test evaluation")
    log.close()
    print(f"done: final val loss {val_loss:.4f} (ppl {math.exp(val_loss):.2f}), best {best_val:.4f}")
    return val_loss


if __name__ == "__main__":
    main()
