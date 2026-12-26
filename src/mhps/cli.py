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
    ARCHS,
    DEFAULT_INIT_ACTIVATIONS,
    INIT_ACTIVATIONS,
    BaseLMConfig,
    GPT2Config,
    HiddenInit,
    MHPSConfig,
    MLPType,
    Norm,
    PosEmb,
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
    shared.add_argument("--ffn-mult", type=int, default=4, help="MLP hidden size = ffn_mult * D (2/3 of it for SwiGLU)")
    shared.add_argument("--ffn-hidden", type=int, help="explicit MLP hidden size (overrides --ffn-mult)")
    shared.add_argument("--dropout", type=float, default=0.0)

    arch = parser.add_argument_group("components (shared by MHPS and the baseline; defaults from --arch)")
    arch.add_argument(
        "--arch", choices=list(ARCHS), default="gpt2",
        help="gpt2: LayerNorm, GELU MLP, biases, learned positions; "
        "llama: RMSNorm, SwiGLU, no biases, RoPE (with --model gpt2 the baseline is then a LLaMA-style Transformer)",
    )
    arch.add_argument("--norm", choices=get_args(Norm), help="override the --arch norm")
    arch.add_argument("--mlp", choices=get_args(MLPType), help="override the --arch MLP")
    arch.add_argument(
        "--pos-emb", choices=get_args(PosEmb),
        help="override the --arch positions: learned table added to the input, or rotary embedding of Q and K",
    )
    arch.add_argument("--rope-theta", type=float, default=10000.0, help="RoPE base (--pos-emb rope)")
    arch.add_argument("--no-bias", dest="bias", action="store_const", const=False, help="drop Linear/LayerNorm biases")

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
    mhps.add_argument(
        "--h0", choices=get_args(HiddenInit), default="zero",
        help="initial hidden stream: zero (H_0 = 0), mlp (H_0 = MLP_H(E[x]) + wpe; mlp_based only), "
        "or embed (H_0 = E^H[x] + wpe, a fourth table)",
    )
    mhps.add_argument("--h0-activation", choices=INIT_ACTIVATIONS, default="gelu", help="activation of MLP_H (--h0 mlp)")
    mhps.add_argument(
        "--no-stream-pos", dest="stream_pos", action="store_false",
        help="add the learned position embedding to H_0 only, not to S^Q_0, S^K_0, S^V_0 (requires --h0 mlp)",
    )
    mhps.add_argument(
        "--pos-targets", nargs="+", choices=("h", "q", "k", "v"),
        help="initial streams that get the learned position embedding, e.g. 'v' or 'h' (overrides --no-stream-pos)",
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
    components = dict(ARCHS[args.arch])
    for key in components:  # explicit --norm / --mlp / --pos-emb / --no-bias win over --arch
        if getattr(args, key) is not None:
            components[key] = getattr(args, key)
    shared = dict(
        vocab_size=args.vocab_size,
        max_seq_len=args.max_seq_len,
        rope_theta=args.rope_theta,
        ffn_mult=args.ffn_mult,
        ffn_hidden=args.ffn_hidden,
        dropout=args.dropout,
        **components,
        **sizes,
    )
    if args.model == "gpt2":
        return GPT2Config(**shared)
    return MHPSConfig(
        variant=args.variant,
        init=args.init,
        init_mlp_hidden=args.init_mlp_hidden,
        init_activations=tuple(args.init_activations),
        h0=args.h0,
        h0_activation=args.h0_activation,
        stream_pos=args.stream_pos,
        pos_targets=tuple(args.pos_targets) if args.pos_targets else None,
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
