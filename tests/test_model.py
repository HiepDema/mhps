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
    for transition in ("_test_linear_read", "t1"):  # identity mixing
        cfg = _config(variant="local", transition=transition)
        block = MHPSLocalBlock(cfg, layer_idx=1).eval()
        shape = (1, 6, cfg.n_heads, cfg.head_dim)
        p = AttentionStreams(torch.randn(shape), torch.randn(shape), torch.randn(shape))
        h = torch.randn(shape)

        p_perturbed = AttentionStreams(*(s.clone() for s in p))
        p_perturbed.q[:, :, 0] += 1.0
        h_perturbed = h.clone()
        h_perturbed[:, :, 0] += 1.0

        with torch.no_grad():
            p_out, out = block(p, h)
            p_out_p, out_p = block(p_perturbed, h_perturbed)
        assert not torch.allclose(out[:, :, 0], out_p[:, :, 0]), transition
        assert torch.allclose(out[:, :, 1:], out_p[:, :, 1:]), f"heads interact outside of M ({transition})"
        for s, s_p in zip(p_out, p_out_p):
            assert torch.allclose(s[:, :, 1:], s_p[:, :, 1:]), f"T reads other heads ({transition})"


def test_h0_from_mlp() -> None:
    """h0="mlp": H_0 = MLP_H(E[x]) (+ wpe), and stream_pos=False moves wpe from the streams to H_0 only."""
    torch.manual_seed(0)
    for variant, transition in (("global", "t1"), ("local", "t1")):
        for stream_pos in (True, False):
            cfg = _config(variant=variant, init="mlp_based", transition=transition, h0="mlp", stream_pos=stream_pos)
            model = MHPSModel(cfg)
            ids = torch.randint(0, VOCAB, (2, 12))
            out = model(ids, labels=ids)
            out.loss.backward()
            assert all(p.grad is not None for p in model.parameters()), (variant, stream_pos)
            model.eval()
            perturbed = ids.clone()
            perturbed[:, -1] = (ids[:, -1] + 1) % VOCAB
            with torch.no_grad():
                a, b = model(ids).logits, model(perturbed).logits
            assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5), "future token leaked into the past"

            same = torch.full((1, 6), 5)  # one token repeated: only positions differ
            with torch.no_grad():
                p0, h0 = model.embedding(same)
            expected = (1, 6, cfg.d_model) if variant == "global" else (1, 6, cfg.n_heads, cfg.head_dim)
            assert h0.shape == expected and h0.any()
            assert not torch.allclose(h0[:, 0], h0[:, 1]), "H_0 carries no position"
            assert torch.allclose(p0.q[:, 0], p0.q[:, 1]) == (not stream_pos), "position in the streams"

    base = MHPSModel(_config(init="mlp_based", transition="t1"))
    with_h0 = MHPSModel(_config(init="mlp_based", transition="t1", h0="mlp"))
    assert with_h0.num_parameters() - base.num_parameters() == 2 * 32 * 32 + 2 * 32  # MLP_H, hidden = D
    assert base.embedding(torch.zeros(1, 3, dtype=torch.long))[1] is None


def test_h0_from_mlp() -> None:
    """h0="mlp": H_0 = MLP_H(E[x]) (+ wpe), and stream_pos=False moves wpe from the streams to H_0 only."""
    torch.manual_seed(0)
    for variant in ("global", "local"):
        for stream_pos in (True, False):
            cfg = _config(variant=variant, init="mlp_based", transition="t1", h0="mlp", stream_pos=stream_pos)
            model = MHPSModel(cfg)
            ids = torch.randint(0, VOCAB, (2, 12))
            out = model(ids, labels=ids)
            out.loss.backward()
            assert all(p.grad is not None for p in model.parameters()), (variant, stream_pos)
            model.eval()
            perturbed = ids.clone()
            perturbed[:, -1] = (ids[:, -1] + 1) % VOCAB
            with torch.no_grad():
                a, b = model(ids).logits, model(perturbed).logits
            assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5), "future token leaked into the past"

            same = torch.full((1, 6), 5)  # one token repeated: only positions differ
            with torch.no_grad():
                p0, h0 = model.embedding(same)
            expected = (1, 6, cfg.d_model) if variant == "global" else (1, 6, cfg.n_heads, cfg.head_dim)
            assert h0.shape == expected and h0.any()
            assert not torch.allclose(h0[:, 0], h0[:, 1]), "H_0 carries no position"
            assert torch.allclose(p0.q[:, 0], p0.q[:, 1]) == (not stream_pos), "position in the streams"

    base = MHPSModel(_config(init="mlp_based", transition="t1"))
    with_h0 = MHPSModel(_config(init="mlp_based", transition="t1", h0="mlp"))
    assert with_h0.num_parameters() - base.num_parameters() == 2 * 32 * 32 + 2 * 32  # MLP_H, hidden = D
    assert base.embedding(torch.zeros(1, 3, dtype=torch.long))[1] is None


def test_local_t1_with_m4() -> None:
    """MHPS-L + T1 + M4: runs, stays causal, M4 is the identity at init and
    then mixes heads; parameter counts follow the per-head T1 and the D x D W^M."""
    torch.manual_seed(0)
    for arch in ({}, dict(norm="rmsnorm", mlp="swiglu", bias=False, pos_emb="rope")):
        cfg = _config(variant="local", transition="t1", mixing="m4", **arch)
        model = MHPSModel(cfg)
        ids = torch.randint(0, VOCAB, (2, 12))
        out = model(ids, labels=ids)
        out.loss.backward()
        assert all(p.grad is not None for p in model.parameters())
        model.eval()
        perturbed = ids.clone()
        perturbed[:, -1] = (ids[:, -1] + 1) % VOCAB
        with torch.no_grad():
            a, b = model(ids).logits, model(perturbed).logits
        assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5), "future token leaked into the past"

    cfg = _config(variant="local", transition="t1", mixing="m4")
    mixing = MHPSModel(cfg).blocks[0].mixing
    h_bar = torch.randn(2, 5, cfg.n_heads, cfg.head_dim)
    assert not mixing.proj.weight.any(), "W^M must start at zero after post_init"
    assert torch.equal(mixing(h_bar), h_bar)
    with torch.no_grad():
        mixing.proj.weight.normal_()
        changed = h_bar.clone()
        changed[:, :, 0] += 1.0
        assert not torch.allclose(mixing(changed)[:, :, 1:], mixing(h_bar)[:, :, 1:]), "M4 does not mix heads"

    d_model, n_heads, head_dim, n_layers = cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.n_layers
    base = MHPSModel(_config(variant="local")).num_parameters()
    t1 = n_heads * (head_dim * 3 * head_dim + 3 * head_dim) + 2 * d_model  # c_attn + per-head ln_1
    m4 = d_model * d_model + d_model
    assert MHPSModel(_config(variant="local", transition="t1")).num_parameters() - base == n_layers * t1
    assert MHPSModel(cfg).num_parameters() - base == n_layers * (t1 + m4)


def test_initial_hidden_is_zero_with_variant_shape() -> None:
    ref = torch.empty(0)
    assert MHPSModel(_config(variant="global")).initial_hidden(2, 5, ref).shape == (2, 5, 32)
    h_local = MHPSModel(_config(variant="local")).initial_hidden(2, 5, ref)
    assert h_local.shape == (2, 5, 4, 8) and not h_local.any()


def _readout_configs():
    for transition, n_heads in itertools.product(("t1", "t2", "t3"), (1, 4)):
        yield _config(transition=transition, n_heads=n_heads, t2_gate_rank=4)
    yield _config(transition="t3", t3_alpha="static")


def test_readout_transitions_forward_backward_and_causality() -> None:
    torch.manual_seed(0)
    for cfg in _readout_configs():
        model = MHPSModel(cfg)
        ids = torch.randint(0, VOCAB, (2, 10))
        out = model(ids, labels=ids)
        out.loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"{name} received no gradient ({cfg.transition})"

        model.eval()
        perturbed = ids.clone()
        perturbed[:, -1] = (ids[:, -1] + 1) % VOCAB
        with torch.no_grad():
            a, b = model(ids).logits, model(perturbed).logits
        assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5), cfg.transition


def test_readout_transitions_update_the_streams() -> None:
    torch.manual_seed(0)
    for cfg in _readout_configs():
        transition = MHPSModel(cfg).blocks[0].transition
        shape = (1, 5, cfg.n_heads, cfg.head_dim)
        p = AttentionStreams(torch.randn(shape), torch.randn(shape), torch.randn(shape))
        out = transition(p, torch.randn(1, 5, cfg.d_model))
        assert all(s.shape == shape for s in out), cfg.transition
        assert not torch.allclose(out.q, p.q), cfg.transition


def test_t3_reduces_to_t1_at_initialization() -> None:
    torch.manual_seed(0)
    t1 = MHPSModel(_config(transition="t1")).eval()
    ids = torch.randint(0, VOCAB, (2, 10))
    for alpha in ("static", "dynamic"):
        t3 = MHPSModel(_config(transition="t3", t3_alpha=alpha)).eval()
        missing, unexpected = t3.load_state_dict(t1.state_dict(), strict=False)
        assert not unexpected and all(k.endswith(("alpha", "alpha_proj")) for k in missing), missing
        with torch.no_grad():
            assert torch.allclose(t1(ids).logits, t3(ids).logits, atol=1e-6), alpha


def test_t2_gate_starts_close_to_pass_through() -> None:
    cfg = _config(transition="t2", t2_gate_rank=4, t2_gate_bias=4.0)
    transition = MHPSModel(cfg).blocks[0].transition
    assert torch.all(transition.gate_bias == 4.0), "post_init overwrote the gate bias"
    shape = (1, 5, cfg.n_heads, cfg.head_dim)
    p = AttentionStreams(torch.randn(shape), torch.randn(shape), torch.randn(shape))
    with torch.no_grad():
        out = transition(p, torch.zeros(1, 5, cfg.d_model))
    assert torch.allclose(out.q, p.q, atol=0.05 * p.q.abs().max())


def test_readout_parameter_counts() -> None:
    """T1 adds ln_1 (2D) + c_attn (3D^2 + 3D); T2 adds the rank-k gate; T3 adds alpha."""
    d_model, n_heads, n_layers, rank = 32, 4, 2, 4

    def extra(**overrides) -> int:
        base = MHPSModel(_config()).num_parameters()
        return (MHPSModel(_config(**overrides)).num_parameters() - base) // n_layers

    t1 = 3 * d_model**2 + 5 * d_model
    assert extra(transition="t1") == t1
    assert extra(transition="t2", t2_gate_rank=rank) == t1 + 3 * d_model * rank + 3 * rank + 3 * rank * d_model + 3 * d_model
    assert extra(transition="t3", t3_alpha="static") == t1 + 9 * n_heads
    assert extra(transition="t3", t3_alpha="dynamic") == t1 + 9 * n_heads * d_model


def test_config_validation() -> None:
    _expect_raises(ValueError, lambda: _config(d_model=30, n_heads=4))
    _expect_raises(ValueError, lambda: MHPSModel(_config())(torch.zeros(1, 65, dtype=torch.long)))
    _expect_raises(ValueError, lambda: _config(variant="hybrid"))
    _expect_raises(ValueError, lambda: _config(init="shared"))
    _expect_raises(ValueError, lambda: _config(init_activations=("gelu", "silu", "swish")))
    _expect_raises(ValueError, lambda: MHPSModel(_config(transition="missing")))
    _expect_raises(ValueError, lambda: MHPSModel(_config(variant="local", mixing="missing")))
    for transition in ("t2", "t3"):
        _expect_raises(ValueError, lambda: MHPSModel(_config(variant="local", transition=transition)))
    _expect_raises(ValueError, lambda: _config(t2_gate_rank=0))
    _expect_raises(ValueError, lambda: _config(t3_alpha="learned"))
    _expect_raises(ValueError, lambda: _config(h0="mlp"))  # needs init="mlp_based"
    _expect_raises(ValueError, lambda: _config(init="mlp_based", stream_pos=False))  # needs h0="mlp"
    _expect_raises(ValueError, lambda: _config(init="mlp_based", h0="mlp", h0_activation="swish"))
    _expect_raises(ValueError, lambda: _config(h0="mlp"))  # needs init="mlp_based"
    _expect_raises(ValueError, lambda: _config(init="mlp_based", stream_pos=False))  # needs h0="mlp"
    _expect_raises(ValueError, lambda: _config(init="mlp_based", h0="mlp", h0_activation="swish"))


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")
