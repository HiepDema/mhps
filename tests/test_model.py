"""Shape, causality, and plumbing tests for MHPS.

Run with ``pytest`` or directly with ``python tests/test_model.py``.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import torch
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mhps import (  # noqa: E402
    AttentionStreams,
    MHPSConfig,
    MHPSModel,
    Mixing,
    Transition,
    register_mixing,
    register_transition,
)
from mhps.blocks import MHPSLocalBlock  # noqa: E402
from mhps.layers import HeadwiseLinear  # noqa: E402

VOCAB = 97


# --- Test-only T and M that read every input, so the plumbing is exercised. ---


@register_transition("_test_linear_read")
class LinearReadTransition(Transition):
    """S^r_l = S^r_{l-1} + read(H_{l-1}); headwise for MHPS-L, global for MHPS-G."""

    def __init__(self, config: MHPSConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        if config.variant == "global":
            self.read = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        else:
            self.read = HeadwiseLinear(config.n_heads, config.head_dim, 3 * config.head_dim)

    def forward(self, p_prev: AttentionStreams, h_prev: Tensor) -> AttentionStreams:
        delta = self.read(h_prev)
        if self.config.variant == "global":
            delta = delta.unflatten(-1, (3, self.config.n_heads, self.config.head_dim))
            dq, dk, dv = delta.unbind(dim=2)
        else:
            dq, dk, dv = delta.chunk(3, dim=-1)
        return AttentionStreams(p_prev.q + dq, p_prev.k + dk, p_prev.v + dv)


@register_mixing("_test_head_matrix")
class HeadMatrixMixing(Mixing):
    def __init__(self, config: MHPSConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        self.beta = nn.Parameter(torch.eye(config.n_heads))

    def forward(self, h_bar: Tensor) -> Tensor:
        return torch.einsum("ij,btjd->btid", self.beta, h_bar)


# --- Helpers ---


def _config(**overrides) -> MHPSConfig:
    base = dict(vocab_size=VOCAB, d_model=32, n_layers=2, n_heads=4, max_seq_len=64)
    base.update(overrides)
    return MHPSConfig(**base)


def _expect_raises(exc: type[Exception], fn) -> None:
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def _all_configs():
    for variant, init, n_heads in itertools.product(("global", "local"), ("distinct", "mlp_based"), (1, 4)):
        yield _config(
            variant=variant,
            init=init,
            n_heads=n_heads,
            transition="_test_linear_read",
            mixing="_test_head_matrix",
        )


# --- Tests ---


def test_forward_backward_all_variants() -> None:
    torch.manual_seed(0)
    for cfg in _all_configs():
        model = MHPSModel(cfg)
        ids = torch.randint(0, VOCAB, (2, 10))
        out = model(ids, labels=ids)
        assert out.logits.shape == (2, 10, VOCAB), cfg
        assert torch.isfinite(out.loss), cfg
        out.loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"{name} received no gradient ({cfg.variant}, {cfg.init})"


def test_placeholder_t_and_m_run() -> None:
    for variant in ("global", "local"):
        model = MHPSModel(_config(variant=variant))
        assert model(torch.randint(0, VOCAB, (1, 8))).logits.shape == (1, 8, VOCAB)


def test_causality() -> None:
    torch.manual_seed(0)
    for cfg in _all_configs():
        model = MHPSModel(cfg).eval()
        ids = torch.randint(0, VOCAB, (1, 12))
        perturbed = ids.clone()
        perturbed[0, -1] = (ids[0, -1] + 1) % VOCAB
        with torch.no_grad():
            a = model(ids).logits
            b = model(perturbed).logits
        assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5), "future token leaked into the past"
        assert not torch.allclose(a[:, -1], b[:, -1]), "last position ignores its own token"


def test_local_heads_communicate_only_through_mixing() -> None:
    torch.manual_seed(0)
    cfg = _config(variant="local", transition="_test_linear_read")  # identity mixing
    block = MHPSLocalBlock(cfg, layer_idx=1).eval()
    shape = (1, 6, cfg.n_heads, cfg.head_dim)
    p = AttentionStreams(torch.randn(shape), torch.randn(shape), torch.randn(shape))
    h = torch.randn(shape)

    p_perturbed = AttentionStreams(*(s.clone() for s in p))
    p_perturbed.q[:, :, 0] += 1.0
    h_perturbed = h.clone()
    h_perturbed[:, :, 0] += 1.0

    with torch.no_grad():
        _, out = block(p, h)
        _, out_p = block(p_perturbed, h_perturbed)
    assert not torch.allclose(out[:, :, 0], out_p[:, :, 0])
    assert torch.allclose(out[:, :, 1:], out_p[:, :, 1:]), "heads interact outside of M"


def test_initial_hidden_is_zero_with_variant_shape() -> None:
    ref = torch.empty(0)
    assert MHPSModel(_config(variant="global")).initial_hidden(2, 5, ref).shape == (2, 5, 32)
    h_local = MHPSModel(_config(variant="local")).initial_hidden(2, 5, ref)
    assert h_local.shape == (2, 5, 4, 8) and not h_local.any()


def test_config_validation() -> None:
    _expect_raises(ValueError, lambda: _config(d_model=30, n_heads=4))
    _expect_raises(ValueError, lambda: MHPSModel(_config())(torch.zeros(1, 65, dtype=torch.long)))
    _expect_raises(ValueError, lambda: _config(variant="hybrid"))
    _expect_raises(ValueError, lambda: _config(init="shared"))
    _expect_raises(ValueError, lambda: _config(init_activations=("gelu", "silu", "swish")))
    _expect_raises(ValueError, lambda: MHPSModel(_config(transition="missing")))
    _expect_raises(ValueError, lambda: MHPSModel(_config(variant="local", mixing="missing")))


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")
