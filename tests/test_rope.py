"""Tests for the rotary position embedding (--pos-emb rope).

Run with ``pytest`` or directly with ``python tests/test_rope.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mhps import GPT2Config, GPT2Model, MHPSConfig, MHPSModel  # noqa: E402
from mhps.cli import add_model_args, config_from_args  # noqa: E402
from mhps.layers import RotaryEmbedding  # noqa: E402

VOCAB = 97


def _mhps_config(**overrides) -> MHPSConfig:
    base = dict(vocab_size=VOCAB, d_model=64, n_layers=3, n_heads=4, max_seq_len=64, pos_emb="rope")
    base.update(overrides)
    return MHPSConfig(**base)


def _models(**overrides):
    """MHPS-G (distinct + T1, mlp_based + T3), MHPS-L, and GPT-2, all with RoPE."""
    torch.manual_seed(0)
    configs = [
        _mhps_config(init="distinct", transition="t1", **overrides),
        _mhps_config(init="mlp_based", transition="t3", **overrides),
        _mhps_config(variant="local", **overrides),
    ]
    return [MHPSModel(c) for c in configs] + [GPT2Model(GPT2Config.from_config(configs[0]))]


def test_scores_depend_only_on_relative_position() -> None:
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=16, max_seq_len=32)
    q, k = torch.randn(1, 1, 2, 16), torch.randn(1, 1, 2, 16)
    rq, rk = rope(q.expand(1, 32, 2, 16)), rope(k.expand(1, 32, 2, 16))
    scores = torch.einsum("btnd,bsnd->ntsb", rq, rk)[..., 0]  # (N, T, S)
    for offset in (0, 3, 7):
        diag = torch.diagonal(scores, offset=-offset, dim1=1, dim2=2)
        assert torch.allclose(diag, diag[:, :1].expand_as(diag), atol=1e-4), offset
    assert torch.allclose(rq[:, 0], q[:, 0]), "position 0 is not rotated"
    assert torch.allclose(rq.norm(dim=-1), q.norm(dim=-1).expand(1, 32, 2), atol=1e-5), "rotation changes norms"


def test_rope_replaces_the_position_table() -> None:
    for model in _models():
        names = [n for n, _ in model.named_parameters()]
        assert not any("wpe" in n for n in names), names
        assert not any(".cos" in k or ".sin" in k for k in model.state_dict()), "RoPE tables saved in checkpoint"
    learned = MHPSModel(_mhps_config(init="distinct", transition="t1", pos_emb="learned"))
    rope = MHPSModel(_mhps_config(init="distinct", transition="t1"))
    assert learned.num_parameters() - rope.num_parameters() == 64 * 64  # max_seq_len x D


def test_forward_backward_and_causality() -> None:
    for model in _models():
        model.eval()
        ids = torch.randint(0, VOCAB, (2, 12))
        out = model(ids, labels=ids)
        assert out.logits.shape == (2, 12, VOCAB) and torch.isfinite(out.loss)
        out.loss.backward()
        perturbed = ids.clone()
        perturbed[:, -1] = (ids[:, -1] + 1) % VOCAB
        with torch.no_grad():
            a, b = model(ids).logits, model(perturbed).logits
        assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5), "future token leaked into the past"


def test_models_see_token_order() -> None:
    """Without any position signal, causal attention is invariant to reordering the prefix."""
    for model in _models():
        model.eval()
        ids = torch.randint(0, VOCAB, (1, 10))
        swapped = ids.clone()
        swapped[0, [2, 5]] = ids[0, [5, 2]]
        with torch.no_grad():
            a, b = model(ids).logits[:, -1], model(swapped).logits[:, -1]
        assert not torch.allclose(a, b, atol=1e-4), type(model).__name__


def test_cli_and_validation() -> None:
    parse = add_model_args(__import__("argparse").ArgumentParser()).parse_args
    small = ["--d-model", "32", "--n-layers", "2", "--n-heads", "4", "--vocab-size", "97"]
    for model in ("mhps", "gpt2"):
        config = config_from_args(parse(["--model", model, "--pos-emb", "rope", "--rope-theta", "500", *small]))
        assert (config.pos_emb, config.rope_theta) == ("rope", 500.0)
    assert config_from_args(parse(small)).pos_emb == "learned"
    for bad in (dict(pos_emb="alibi"), dict(d_model=36, n_heads=4)):  # head_dim 9 is odd
        try:
            _mhps_config(**bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad}")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")
