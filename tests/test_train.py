"""Tests for the training script and data preparation, on tiny synthetic data.

Run with ``pytest`` or directly with ``python tests/test_train.py``.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train  # noqa: E402
from prepare_data import SplitWriter, wikitext_documents  # noqa: E402

VOCAB = 97
TINY = [
    "--d-model", "32", "--n-layers", "2", "--n-heads", "4", "--vocab-size", str(VOCAB), "--max-seq-len", "32",
    "--seq-len", "16", "--batch-size", "2", "--grad-accum", "2", "--warmup-steps", "2",
    "--eval-interval", "2", "--eval-iters", "2", "--test-iters", "2", "--bench-iters", "2",
    "--log-interval", "1", "--device", "cpu",
]
TRAIN_METRICS = {"train_loss", "lr", "grad_norm", "step_ms", "tok_per_s", "tflops", "flops", "peak_mem_gb"}
EVAL_METRICS = {"val_loss", "val_ppl", "val_acc", "latency_ms", "infer_tok_per_s", "flops"}


def _write_data(data_dir: Path) -> None:
    rng = np.random.default_rng(0)
    for split, n in (("train", 5000), ("val", 1000), ("test", 1000)):
        rng.integers(0, VOCAB, n, dtype=np.uint16).tofile(data_dir / f"{split}.bin")
    (data_dir / "meta.json").write_text(json.dumps({"vocab_size": VOCAB}))


def _run(argv: list[str]) -> float:
    with contextlib.redirect_stdout(io.StringIO()):
        return train.main(argv)


def _log(out_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (out_dir / "log.jsonl").read_text().splitlines()]


def test_train_baselines_and_mhps() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_data(tmp)
        for name, model_args in (
            ("gpt2", ["--model", "gpt2"]),
            ("mhps", ["--model", "mhps", "--init", "mlp_based", "--transition", "t3"]),
            ("llama", ["--model", "gpt2", "--arch", "llama"]),
            ("mhps-llama", ["--model", "mhps", "--arch", "llama", "--init", "distinct", "--transition", "t1"]),
        ):
            out = tmp / name
            val_loss = _run([*model_args, *TINY, "--data-dir", str(tmp), "--out-dir", str(out), "--max-steps", "4"])
            rows = _log(out)
            evals = [r for r in rows if "val_loss" in r]
            trains = [r for r in rows if "train_loss" in r]
            assert [r["step"] for r in evals] == [0, 2, 4], name
            assert [r["step"] for r in trains] == [1, 2, 3, 4], name
            assert all(TRAIN_METRICS <= r.keys() for r in trains), trains[0].keys()
            assert all(EVAL_METRICS <= r.keys() for r in evals), evals[0].keys()
            assert all(0 <= r["val_acc"] <= 1 and r["latency_ms"] > 0 for r in evals)
            assert {"test_loss", "test_ppl", "test_acc"} <= rows[-1].keys(), "missing final test evaluation"
            assert np.isfinite(val_loss), name
            run = json.loads((out / "run.json").read_text())
            assert run["config"]["class"] == ("MHPSConfig" if name.startswith("mhps") else "GPT2Config")
            assert 0 < run["flops_per_token_forward"] < run["flops_per_token_train"]
            assert trains[-1]["flops"] == 4 * run["tokens_per_step"] * run["flops_per_token_train"]
            assert (out / "ckpt.pt").exists()


def test_flops_count_attention_and_match_the_analytic_estimate() -> None:
    """Forward FLOPs/token ~ 2 * (matmul params) + 4 * L * T * D (attention scores and values)."""
    from mhps import GPT2Config, GPT2Model

    seq_len, d_model, n_layers = 64, 32, 2
    model = GPT2Model(GPT2Config(vocab_size=VOCAB, d_model=d_model, n_layers=n_layers, n_heads=4, max_seq_len=seq_len))
    forward, step = train.measure_flops(model, seq_len, torch.device("cpu"))
    matmul_params = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear))
    assert forward == 2 * matmul_params + 4 * n_layers * seq_len * d_model
    assert step == 3 * forward
    assert all(p.grad is None for p in model.parameters()), "measuring FLOPs must not leave gradients behind"


def test_accuracy_is_one_for_a_model_that_predicts_the_next_token() -> None:
    class Oracle(torch.nn.Module):
        def forward(self, x, labels=None):
            logits = torch.nn.functional.one_hot(torch.roll(x, -1, dims=1), VOCAB).float() * 30
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), x[:, 1:].flatten())
            return CausalLMOutput(logits=logits, loss=loss)

    from mhps import CausalLMOutput

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_data(tmp)
        args = train.add_train_args(train.argparse.ArgumentParser()).parse_args(
            ["--out-dir", "x", "--batch-size", "2", "--seq-len", "16"]
        )
        metrics = train.evaluate(Oracle(), tmp / "val.bin", 3, args, torch.device("cpu"), contextlib.nullcontext)
        assert metrics["acc"] == 1.0 and metrics["loss"] < 1e-3


def test_split_writer_follows_the_ratios() -> None:
    class FakeEncoding:
        eot_token = 0

        def encode_ordinary_batch(self, texts):
            return [[1] * len(t) for t in texts]

    rng = np.random.default_rng(0)
    texts = ["x" * int(n) for n in rng.integers(1, 200, 3000)]
    with tempfile.TemporaryDirectory() as tmp:
        writer = SplitWriter(Path(tmp), FakeEncoding(), (0.7, 0.2, 0.1))
        for i in range(0, len(texts), 256):
            writer.write(texts[i : i + 256])
        writer.close()
        sizes = {s: (Path(tmp) / f"{s}.bin").stat().st_size // 2 for s in ("train", "val", "test")}
    assert sizes == writer.counts
    total = sum(sizes.values())
    for split, ratio in (("train", 0.7), ("val", 0.2), ("test", 0.1)):
        assert abs(sizes[split] / total - ratio) < 200 / total, (split, sizes)


def test_resume_matches_an_uninterrupted_run() -> None:
    for model_args in (["--init", "mlp_based", "--transition", "t1"], ["--arch", "llama", "--transition", "t1"]):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _write_data(tmp)
            argv = [*model_args, *TINY, "--data-dir", str(tmp)]
            full = _run([*argv, "--out-dir", str(tmp / "full"), "--max-steps", "4"])
            _run([*argv, "--out-dir", str(tmp / "split"), "--max-steps", "2"])
            resumed = _run([*argv, "--out-dir", str(tmp / "split"), "--max-steps", "4", "--resume"])
            assert abs(full - resumed) < 1e-5, (model_args, full, resumed)
            val_steps = [r["step"] for r in _log(tmp / "split") if "val_loss" in r]
            assert val_steps == [0, 2, 4], "a resumed run must not re-evaluate its checkpoint step"


def test_existing_run_is_not_overwritten() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_data(tmp)
        argv = [*TINY, "--data-dir", str(tmp), "--out-dir", str(tmp / "run"), "--max-steps", "1"]
        _run(argv)
        try:
            _run(argv)
        except FileExistsError:
            return
        raise AssertionError("a second run silently appended to an existing log")


def test_batch_order_depends_only_on_data_seed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_data(tmp)
        a = train.TokenBatches(tmp / "train.bin", 4, 16, seed=0)
        b = train.TokenBatches(tmp / "train.bin", 4, 16, seed=0)
        torch.manual_seed(123)  # model initialization must not shift the batch order
        cpu = torch.device("cpu")
        assert all(torch.equal(a.next(cpu), b.next(cpu)) for _ in range(3))


def test_weight_decay_groups() -> None:
    args = train.add_train_args(train.argparse.ArgumentParser()).parse_args(["--out-dir", "x"])
    from mhps import MHPSConfig, MHPSModel

    model = MHPSModel(MHPSConfig(
        vocab_size=VOCAB, d_model=32, n_layers=1, n_heads=4, init="mlp_based", transition="t3", t3_alpha="static"
    ))
    decayed, plain = (set(map(id, g["params"])) for g in train.build_optimizer(model, args, torch.device("cpu")).param_groups)
    names = {id(p): n for n, p in model.named_parameters()}
    decayed_names = sorted(names[i] for i in decayed)
    assert "blocks.0.transition.c_attn.weight" in decayed_names
    assert "embedding.token.weight" in decayed_names
    assert not any(n.endswith(("bias", "alpha")) or "norm" in n or "ln" in n for n in decayed_names), decayed_names
    assert decayed.isdisjoint(plain) and len(decayed) + len(plain) == len(names)


def test_lr_schedule() -> None:
    args = train.add_train_args(train.argparse.ArgumentParser()).parse_args(
        ["--out-dir", "x", "--lr", "1e-3", "--min-lr", "1e-4", "--warmup-steps", "10", "--max-steps", "110"]
    )
    assert abs(train.lr_at(9, args) - 1e-3) < 1e-12
    assert abs(train.lr_at(60, args) - 5.5e-4) < 1e-12
    assert abs(train.lr_at(110, args) - 1e-4) < 1e-12


def test_wikitext_documents_split_at_titles() -> None:
    rows = ["", " = A = \n", "", " = = Section = = \n", " text a \n", " = B = \n", " text b \n"]
    docs = list(wikitext_documents(rows))
    assert len(docs) == 2
    assert docs[0].startswith(" = A = ") and " = = Section = = " in docs[0]
    assert docs[1] == " = B = \n text b \n"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")
