"""Command-line options for choosing a model configuration.

Every architectural choice is exposed as an argument with a fixed set of
choices, so an entry point only needs:

    parser = argparse.ArgumentParser()
    add_model_args(parser)
    args = parser.parse_args()
    model = build_model(config_from_args(args))

The choices of ``--transition`` and ``--mixing`` are read from the registries,
so newly registered implementations appear automatically.
"""

from __future__ import annotations

import argparse
from typing import get_args

from .baselines import GPT2Model
from .config import (
    DEFAULT_INIT_ACTIVATIONS,
    INIT_ACTIVATIONS,
    BaseLMConfig,
    GPT2Config,
    MHPSConfig,
    StreamInit,
    T3Alpha,
    Variant,
)
from .mixing import MIXINGS
from .model import MHPSModel
from .modeling import CausalLM
from .presets import PRESETS
from .transitions import TRANSITIONS

MODELS = ("mhps", "gpt2")


def add_model_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Adds the model-selection arguments to ``parser``."""
    shared = parser.add_argument_group("model (shared by MHPS and GPT-2)")
    shared.add_argument("--model", choices=MODELS, default="mhps", help="architecture")
    shared.add_argument("--preset", choices=list(PRESETS), default="gpt2-mini", help="model size")
    shared.add_argument("--vocab-size", type=int, default=50257)
    shared.add_argument("--max-seq-len", type=int, default=1024, help="size of the position table")
    shared.add_argument("--d-model", type=int, help="override the preset's D")
    shared.add_argument("--n-layers", type=int, help="override the preset's L")
    shared.add_argument("--n-heads", type=int, help="override the preset's N (1 = single-head MHPS)")
    shared.add_argument("--ffn-mult", type=int, default=4, help="MLP hidden size = ffn_mult * D")
    shared.add_argument("--dropout", type=float, default=0.0)
    shared.add_argument("--no-bias", dest="bias", action="store_false", help="drop Linear/LayerNorm biases")

    mhps = parser.add_argument_group("MHPS (ignored with --model gpt2)")
    mhps.add_argument(
        "--variant", choices=get_args(Variant), default="global",
        help="global: MHPS-G (shared hidden stream); local: MHPS-L (per-head hidden streams + M)",
    )
    mhps.add_argument(
        "--init", choices=get_args(StreamInit), default="distinct",
        help="distinct: E^Q, E^K, E^V; mlp_based: shared embedding + MLP_Q, MLP_K, MLP_V",
    )
    mhps.add_argument("--init-mlp-hidden", type=int, help="hidden size of the init MLPs (mlp_based)")
    mhps.add_argument(
        "--init-activations", nargs=3, choices=INIT_ACTIVATIONS, default=list(DEFAULT_INIT_ACTIVATIONS),
        metavar=("PHI_Q", "PHI_K", "PHI_V"), help="activations of the init MLPs (mlp_based)",
    )
    mhps.add_argument("--transition", choices=sorted(TRANSITIONS), default="identity", help="transition function T")
    mhps.add_argument("--mixing", choices=sorted(MIXINGS), default="identity", help="cross-head mixing M (local only)")
    mhps.add_argument("--t2-gate-rank", type=int, default=64, help="rank k of the T2 gate")
    mhps.add_argument("--t2-gate-bias", type=float, default=2.0, help="initial T2 gate bias (> 0: close to pass-through)")
    mhps.add_argument(
        "--t3-alpha", choices=get_args(T3Alpha), default="dynamic",
        help="T3 stream mixing: static (learned per head) or dynamic (token-dependent)",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> BaseLMConfig:
    """Builds an ``MHPSConfig`` or ``GPT2Config`` from parsed arguments."""
    sizes = dict(PRESETS[args.preset])
    for key in ("d_model", "n_layers", "n_heads"):
        if getattr(args, key) is not None:
            sizes[key] = getattr(args, key)
    shared = dict(
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len,
        ffn_mult=args.ffn_mult,
        bias=args.bias,
        dropout=args.dropout,
        **sizes,
    )
    if args.model == "gpt2":
        return GPT2Config(**shared)
    return MHPSConfig(
        variant=args.variant,
        init=args.init,
        init_mlp_hidden=args.init_mlp_hidden,
        init_activations=tuple(args.init_activations),
        transition=args.transition,
        mixing=args.mixing,
        t2_gate_rank=args.t2_gate_rank,
        t2_gate_bias=args.t2_gate_bias,
        t3_alpha=args.t3_alpha,
        **shared,
    )


def build_model(config: BaseLMConfig) -> CausalLM:
    """Instantiates the model that matches ``config``."""
    if isinstance(config, MHPSConfig):
        return MHPSModel(config)
    if isinstance(config, GPT2Config):
        return GPT2Model(config)
    raise TypeError(f"unsupported config type {type(config).__name__}")
