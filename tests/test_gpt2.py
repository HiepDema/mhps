"""Tests for the GPT-2 baseline and its fairness against MHPS.

Run with ``pytest`` or directly with ``python tests/test_gpt2.py``.
"""

from __future__ import annotations

import math
import sys
from dataclasses import fields
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpt2_reference  # noqa: E402
from mhps import BaseLMConfig, GPT2Config, GPT2Model, MHPSConfig, MHPSModel  # noqa: E402

VOCAB = 97


def _mhps_config(**overrides) -> MHPSConfig:
    base = dict(vocab_size=VOCAB, d_model=64, n_layers=3, n_heads=4, max_seq_len=64)
    base.update(overrides)
    return MHPSConfig(**base)


def _shapes(module: torch.nn.Module) -> dict[str, tuple[int, ...]]:
    return {k: tuple(v.shape) for k, v in module.state_dict().items()}


def test_forward_backward() -> None:
    torch.manual_seed(0)
    for bias in (True, False):
        model = GPT2Model(GPT2Config.from_config(_mhps_config(bias=bias)))
        ids = torch.randint(0, VOCAB, (2, 10))
        out = model(ids, labels=ids)
        assert out.logits.shape == (2, 10, VOCAB)
        assert torch.isfinite(out.loss)
        out.loss.backward()
        assert all(p.grad is not None for p in model.parameters())


def test_causality() -> None:
    torch.manual_seed(0)
    model = GPT2Model(GPT2Config.from_config(_mhps_config())).eval()
    ids = torch.randint(0, VOCAB, (1, 12))
    perturbed = ids.clone()
    perturbed[0, -1] = (ids[0, -1] + 1) % VOCAB
    with torch.no_grad():
        a = model(ids).logits
        b = model(perturbed).logits
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5)
    assert not torch.allclose(a[:, -1], b[:, -1])


def test_matches_nanogpt_reference() -> None:
    """With copied weights, the baseline reproduces nanoGPT's GPT-2 logits."""
    torch.manual_seed(0)
    for bias in (True, False):
        cfg = GPT2Config(vocab_size=VOCAB, d_model=64, n_layers=3, n_heads=4, max_seq_len=32, bias=bias)
        model = GPT2Model(cfg).eval()
        with torch.no_grad():  # non-trivial LayerNorm parameters
            for name, param in model.named_parameters():
                if "ln_" in name:
                    param.uniform_(0.5, 1.5) if name.endswith("weight") else param.uniform_(-0.1, 0.1)

        ref = gpt2_reference.GPT(
            gpt2_reference.GPTConfig(
                block_size=cfg.max_seq_len,
                vocab_size=cfg.vocab_size,
                n_layer=cfg.n_layers,
                n_head=cfg.n_heads,
                n_embd=cfg.d_model,
                bias=cfg.bias,
            )
        ).eval()
        state = {"lm_head.weight": model.lm_head.weight}
        for name, tensor in model.state_dict().items():
            if name.startswith("blocks."):
                state["transformer.h." + name.removeprefix("blocks.")] = tensor
            elif not name.startswith("lm_head"):
                state["transformer." + name] = tensor
        missing, unexpected = ref.load_state_dict(state, strict=False)
        assert not unexpected and all(k.endswith("attn.bias") for k in missing), (missing, unexpected)
        assert model.num_parameters() == sum(p.numel() for p in ref.parameters())

        ids = torch.randint(0, VOCAB, (2, 20))
        with torch.no_grad():
            ours = model(ids).logits
            theirs = ref(ids)
        assert torch.allclose(ours, theirs, atol=1e-5), (ours - theirs).abs().max()


def test_gpt2_initialization() -> None:
    """GPT-2 init: N(0, 0.02), zero biases, and N(0, 0.02/sqrt(2L)) for c_proj, in both models."""
    torch.manual_seed(0)
    cfg = _mhps_config(d_model=256, n_layers=4, n_heads=4, vocab_size=1000)
    residual_std = 0.02 / math.sqrt(2 * cfg.n_layers)
    models = [GPT2Model(GPT2Config.from_config(cfg))]
    models += [MHPSModel(_mhps_config(**{**vars(cfg), "variant": v})) for v in ("global", "local")]
    for model in models:
        for name, param in model.named_parameters():
            if name.endswith("c_proj.weight"):
                assert math.isclose(param.std().item(), residual_std, rel_tol=0.05), name
            elif name.endswith("bias") and "ln" not in name and "norm" not in name:
                assert not param.any(), name
        assert math.isclose(model.lm_head.weight.std().item(), 0.02, rel_tol=0.05)


def test_from_config_copies_every_shared_field() -> None:
    mhps_cfg = _mhps_config(ffn_mult=3, bias=False, norm_eps=1e-6, dropout=0.1, init_std=0.01)
    base_cfg = GPT2Config.from_config(mhps_cfg)
    for f in fields(BaseLMConfig):
        assert getattr(base_cfg, f.name) == getattr(mhps_cfg, f.name), f.name


def test_shared_components_are_identical() -> None:
    """Everything outside the MHPS design matches the baseline exactly."""
    mhps = MHPSModel(_mhps_config(variant="global"))
    base = GPT2Model(GPT2Config.from_config(mhps.config))

    assert _shapes(mhps.ln_f) == _shapes(base.ln_f)
    assert _shapes(mhps.lm_head) == _shapes(base.lm_head)
    assert _shapes(mhps.embedding.wpe) == _shapes(base.wpe)
    for m_block, b_block in zip(mhps.blocks, base.blocks):
        assert type(m_block.mlp) is type(b_block.mlp)
        assert _shapes(m_block.mlp) == _shapes(b_block.mlp)
        assert _shapes(m_block.ln_2) == _shapes(b_block.ln_2)
        assert _shapes(m_block.c_proj) == _shapes(b_block.attn.c_proj)


def test_parameter_difference_is_exactly_the_design() -> None:
    """Without T, MHPS-G drops c_attn (3D^2 + 3D) and ln_1 (2D), and adds three
    per-head stream LayerNorms (3 x 2D) per layer."""
    cfg = _mhps_config(variant="global")
    mhps = MHPSModel(cfg)
    base = GPT2Model(GPT2Config.from_config(cfg))
    d_model, n_layers = cfg.d_model, cfg.n_layers
    expected = n_layers * (3 * d_model**2 + 3 * d_model + 2 * d_model - 6 * d_model)
    diff = base.num_parameters(exclude_embeddings=True) - mhps.num_parameters(exclude_embeddings=True)
    assert diff == expected, (diff, expected)


def test_local_mlp_width_matches_baseline() -> None:
    cfg = _mhps_config(variant="local")
    mhps = MHPSModel(cfg)
    base = GPT2Model(GPT2Config.from_config(cfg))
    local_mlp = mhps.blocks[0].mlp
    assert local_mlp.c_fc.n_heads * local_mlp.c_fc.out_features == base.blocks[0].mlp.c_fc.out_features


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")
