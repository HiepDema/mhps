"""Tests for the LLaMA-style components (--arch llama: RMSNorm, SwiGLU, RoPE, no biases).

Run with ``pytest`` or directly with ``python tests/test_arch.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mhps import GPT2Config, GPT2Model, MHPSConfig, MHPSModel  # noqa: E402
from mhps.cli import add_model_args, config_from_args  # noqa: E402
from mhps.config import ARCHS  # noqa: E402
from mhps.layers import MLP, LayerNorm, RMSNorm  # noqa: E402

VOCAB = 97
LLAMA = ARCHS["llama"]


def _parse(argv: list[str]) -> argparse.Namespace:
    return add_model_args(argparse.ArgumentParser()).parse_args(argv)


def _mhps_config(**overrides) -> MHPSConfig:
    base = dict(vocab_size=VOCAB, d_model=64, n_layers=3, n_heads=4, max_seq_len=64, **LLAMA)
    base.update(overrides)
    return MHPSConfig(**base)


def _models():
    torch.manual_seed(0)
    configs = [
        _mhps_config(init="distinct", transition="t1"),
        _mhps_config(init="mlp_based", transition="t2"),
        _mhps_config(variant="local"),
    ]
    return [MHPSModel(c) for c in configs] + [GPT2Model(GPT2Config.from_config(configs[0]))]


def test_rmsnorm_matches_reference() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 5, 4, 8)
    norm = RMSNorm((4, 8))
    with torch.no_grad():
        norm.weight.copy_(torch.randn(4, 8))
    expected = x / x.pow(2).mean(-1, keepdim=True).add(1e-5).sqrt() * norm.weight
    assert torch.allclose(norm(x), expected, atol=1e-5)


def test_swiglu_mlp() -> None:
    torch.manual_seed(0)
    mlp = MLP(16, 24, bias=False, gated=True)
    x = torch.randn(3, 16)
    gate, up = mlp.c_fc.weight[:24], mlp.c_fc.weight[24:]
    expected = (F.silu(x @ gate.T) * (x @ up.T)) @ mlp.c_proj.weight.T
    assert torch.allclose(mlp(x), expected, atol=1e-5)
    assert _mhps_config(d_model=512, n_heads=8).ffn_hidden_dim == 1408  # ceil(2/3 * 4 * 512 / 64) * 64
    assert _mhps_config(d_model=768, n_heads=12).ffn_hidden_dim == 2048


def test_llama_components_everywhere() -> None:
    for model in _models():
        modules = list(model.modules())
        assert not any(isinstance(m, LayerNorm) for m in modules), type(model).__name__
        assert any(isinstance(m, RMSNorm) for m in modules)
        assert all(m.gated for m in modules if hasattr(m, "gated"))
        names = [n for n, _ in model.named_parameters()]
        assert not any("wpe" in n for n in names)
        # Biases only inside the MHPS-specific mlp_based init MLPs.
        biases = [n for n in names if n.endswith(".bias")]
        assert all(n.startswith("embedding.") for n in biases), biases


def test_forward_backward_and_causality() -> None:
    for model in _models():
        model.eval()
        ids = torch.randint(0, VOCAB, (2, 12))
        out = model(ids, labels=ids)
        assert torch.isfinite(out.loss)
        out.loss.backward()
        perturbed = ids.clone()
        perturbed[:, -1] = (ids[:, -1] + 1) % VOCAB
        with torch.no_grad():
            a, b = model(ids).logits, model(perturbed).logits
        assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5), "future token leaked into the past"


def test_t1_parameter_matched_to_llama_baseline() -> None:
    """MHPS-G + T1 replaces c_attn and ln_1 by the same c_attn and ln_1, plus
    three per-head stream RMSNorms (3 x D weights) per layer."""
    cfg = _mhps_config(init="distinct", transition="t1")
    mhps, base = MHPSModel(cfg), GPT2Model(GPT2Config.from_config(cfg))
    diff = mhps.num_parameters(exclude_embeddings=True) - base.num_parameters(exclude_embeddings=True)
    assert diff == cfg.n_layers * 3 * cfg.d_model, diff


def test_cli_arch_and_overrides() -> None:
    small = ["--d-model", "32", "--n-layers", "2", "--n-heads", "4", "--vocab-size", "97"]
    for model in ("mhps", "gpt2"):
        config = config_from_args(_parse(["--model", model, "--arch", "llama", *small]))
        assert {k: getattr(config, k) for k in LLAMA} == LLAMA
    default = config_from_args(_parse(small))
    assert {k: getattr(default, k) for k in ARCHS["gpt2"]} == ARCHS["gpt2"]
    config = config_from_args(_parse(["--arch", "llama", "--pos-emb", "learned", "--norm", "layernorm", *small]))
    assert (config.pos_emb, config.norm, config.mlp, config.bias) == ("learned", "layernorm", "swiglu", False)
    assert config_from_args(_parse(["--no-bias", *small])).bias is False


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")
