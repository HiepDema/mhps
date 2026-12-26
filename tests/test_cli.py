"""Tests for choosing configurations from the command line.

Run with ``pytest`` or directly with ``python tests/test_cli.py``.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import sys
from dataclasses import fields
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mhps import BaseLMConfig, GPT2Config, GPT2Model, MHPSConfig, MHPSModel  # noqa: E402
from mhps.cli import add_model_args, build_model, config_from_args  # noqa: E402
from mhps.embeddings import DistinctEmbedding, MLPBasedEmbedding  # noqa: E402

SMALL = ["--d-model", "32", "--n-layers", "2", "--n-heads", "4", "--vocab-size", "97", "--max-seq-len", "32"]


def _parse(argv: list[str]) -> argparse.Namespace:
    return add_model_args(argparse.ArgumentParser()).parse_args(argv)


def test_every_mhps_combination_builds_and_runs() -> None:
    for variant, init in itertools.product(("global", "local"), ("distinct", "mlp_based")):
        config = config_from_args(_parse(["--variant", variant, "--init", init, *SMALL]))
        assert isinstance(config, MHPSConfig)
        assert (config.variant, config.init) == (variant, init)
        model = build_model(config)
        assert isinstance(model, MHPSModel)
        expected = DistinctEmbedding if init == "distinct" else MLPBasedEmbedding
        assert isinstance(model.embedding, expected)
        assert model(torch.randint(0, 97, (1, 8))).logits.shape == (1, 8, 97)


def test_gpt2_shares_every_common_field_with_mhps() -> None:
    argv = [*SMALL, "--ffn-mult", "2", "--dropout", "0.1", "--no-bias"]
    mhps_config = config_from_args(_parse(["--model", "mhps", "--variant", "local", *argv]))
    gpt2_config = config_from_args(_parse(["--model", "gpt2", *argv]))
    assert isinstance(gpt2_config, GPT2Config)
    assert isinstance(build_model(gpt2_config), GPT2Model)
    for f in fields(BaseLMConfig):
        assert getattr(gpt2_config, f.name) == getattr(mhps_config, f.name), f.name


def test_preset_and_overrides() -> None:
    config = config_from_args(_parse(["--preset", "gpt2"]))
    assert (config.d_model, config.n_layers, config.n_heads) == (768, 12, 12)
    config = config_from_args(_parse(["--preset", "gpt2", "--n-heads", "1"]))
    assert (config.d_model, config.n_heads, config.head_dim) == (768, 1, 768)


def test_mlp_based_options() -> None:
    args = _parse([*SMALL, "--init", "mlp_based", "--init-mlp-hidden", "48", "--init-activations", "tanh", "gelu", "silu"])
    config = config_from_args(args)
    assert config.init_mlp_hidden == 48
    assert config.init_activations == ("tanh", "gelu", "silu")
    model = build_model(config)
    assert model.embedding.q.fc1.out_features == 48
    assert isinstance(model.embedding.q.act, torch.nn.Tanh)


def test_transition_options() -> None:
    from mhps.transitions.readout import CrossStreamTransition, GatedResidualTransition, ResidualReadTransition

    expected = {"t1": ResidualReadTransition, "t2": GatedResidualTransition, "t3": CrossStreamTransition}
    for name, cls in expected.items():
        model = build_model(config_from_args(_parse([*SMALL, "--transition", name])))
        assert all(type(block.transition) is cls for block in model.blocks), name
        assert model(torch.randint(0, 97, (1, 8))).logits.shape == (1, 8, 97)

    config = config_from_args(_parse([*SMALL, "--transition", "t2", "--t2-gate-rank", "8", "--t2-gate-bias", "3"]))
    assert (config.t2_gate_rank, config.t2_gate_bias) == (8, 3.0)
    assert build_model(config).blocks[0].transition.gate_up.in_features == 8

    config = config_from_args(_parse([*SMALL, "--transition", "t3", "--t3-alpha", "static"]))
    assert config.t3_alpha == "static"
    assert build_model(config).blocks[0].transition.alpha.shape == (4, 3, 3)


def test_h0_options() -> None:
    config = config_from_args(_parse(["--init", "mlp_based", "--h0", "mlp", "--h0-activation", "silu", "--no-stream-pos", *SMALL]))
    assert (config.h0, config.h0_activation, config.stream_pos) == ("mlp", "silu", False)
    config = config_from_args(_parse(SMALL))
    assert (config.h0, config.stream_pos) == ("zero", True)


def test_h0_options() -> None:
    config = config_from_args(_parse(["--init", "mlp_based", "--h0", "mlp", "--h0-activation", "silu", "--no-stream-pos", *SMALL]))
    assert (config.h0, config.h0_activation, config.stream_pos) == ("mlp", "silu", False)
    config = config_from_args(_parse(SMALL))
    assert (config.h0, config.stream_pos) == ("zero", True)


def test_invalid_choices_are_rejected() -> None:
    for argv in (
        ["--init", "shared"], ["--variant", "hybrid"], ["--transition", "missing"], ["--model", "llama"],
        ["--t3-alpha", "learned"],
    ):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                _parse(argv)
        except SystemExit:
            continue
        raise AssertionError(f"{argv} was accepted")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")
