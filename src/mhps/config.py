"""Model configurations.

``BaseLMConfig`` holds every hyperparameter shared by MHPS and the GPT-2
baseline. Both models read these fields through the same layer
implementations, so a comparison only differs in the MHPS-specific design.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal

PosEmb = Literal["learned", "rope"]
Norm = Literal["layernorm", "rmsnorm"]
MLPType = Literal["gelu", "swiglu"]
Variant = Literal["global", "local"]

# Component sets shared by MHPS and the baseline Transformer (--arch).
# "llama" is LLaMA / Qwen without GQA and the Qwen QKV bias: pre-RMSNorm,
# SwiGLU, RoPE, no biases, untied LM head.
ARCHS: dict[str, dict] = {
    "gpt2": dict(norm="layernorm", mlp="gelu", bias=True, pos_emb="learned"),
    "llama": dict(norm="rmsnorm", mlp="swiglu", bias=False, pos_emb="rope"),
}
StreamInit = Literal["distinct", "mlp_based"]
HiddenInit = Literal["zero", "mlp", "embed"]
T3Alpha = Literal["static", "dynamic"]

INIT_ACTIVATIONS = ("gelu", "silu", "relu", "tanh")
DEFAULT_INIT_ACTIVATIONS = ("gelu", "silu", "relu")  # phi_Q, phi_K, phi_V


@dataclass
class BaseLMConfig:
    """Hyperparameters shared by MHPS and the GPT-2 baseline (GPT-2 defaults)."""

    vocab_size: int
    d_model: int = 768  # D (n_embd)
    n_layers: int = 12  # L (n_layer)
    n_heads: int = 12  # N (n_head)
    max_seq_len: int = 1024  # n_ctx / block_size: size of the position table

    # "learned" -> GPT-2 position table wpe added to the input
    # "rope"    -> no wpe; rotary embedding of the (normalized) queries and keys in every layer
    pos_emb: PosEmb = "learned"
    rope_theta: float = 10000.0

    norm: Norm = "layernorm"  # "rmsnorm": LLaMA RMSNorm (no bias) everywhere a LayerNorm would be
    mlp: MLPType = "gelu"  # "swiglu": LLaMA gated MLP with hidden size 2/3 * ffn_mult * D
    ffn_mult: int = 4  # MLP hidden size = ffn_mult * D (GELU)
    ffn_hidden: int | None = None  # explicit MLP hidden size (overrides ffn_mult), e.g. to match parameter counts
    bias: bool = True  # biases in Linear layers and LayerNorms, as in GPT-2
    norm_eps: float = 1e-5
    dropout: float = 0.0
    init_std: float = 0.02  # residual projections (c_proj) use init_std / sqrt(2L)

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.norm not in ("layernorm", "rmsnorm"):
            raise ValueError(f"norm must be 'layernorm' or 'rmsnorm', got {self.norm!r}")
        if self.mlp not in ("gelu", "swiglu"):
            raise ValueError(f"mlp must be 'gelu' or 'swiglu', got {self.mlp!r}")
        if self.pos_emb not in ("learned", "rope"):
            raise ValueError(f"pos_emb must be 'learned' or 'rope', got {self.pos_emb!r}")
        if self.pos_emb == "rope" and self.head_dim % 2 != 0:
            raise ValueError(f"RoPE needs an even head_dim, got {self.head_dim}")

    @property
    def head_dim(self) -> int:
        """d = D / N."""
        return self.d_model // self.n_heads

    @property
    def ffn_hidden_dim(self) -> int:
        """Hidden size of the MLP on a D-dimensional stream.

        SwiGLU has three matrices instead of two, so as in LLaMA its width is
        2/3 of the GELU width (rounded up to a multiple of 64), which keeps the
        MLP parameter count close to GPT-2's. ``ffn_hidden`` overrides both.
        """
        if self.ffn_hidden is not None:
            return self.ffn_hidden
        if self.mlp == "swiglu":
            return -(-2 * self.ffn_mult * self.d_model // 3 // 64) * 64
        return self.ffn_mult * self.d_model


@dataclass
class GPT2Config(BaseLMConfig):
    """GPT-2 baseline (with untied input embedding and LM head)."""

    @classmethod
    def from_config(cls, config: BaseLMConfig) -> GPT2Config:
        """Builds a baseline that shares every common hyperparameter with ``config``."""
        shared = {f.name: getattr(config, f.name) for f in fields(BaseLMConfig)}
        return cls(**shared)


@dataclass
class MHPSConfig(BaseLMConfig):
    """Hyperparameters of an MHPS language model.

    The single-head formulation of the paper corresponds to
    ``variant="global"`` with ``n_heads=1`` (so that ``head_dim == d_model``).
    """

    # "global" -> MHPS-G (one hidden stream of size D shared by all heads)
    # "local"  -> MHPS-L (one hidden stream of size d per head + cross-head mixing)
    variant: Variant = "global"

    # Stream initialization (Section "Streams Initialization").
    # "distinct"  -> three distinct embedding tables E^Q, E^K, E^V
    # "mlp_based" -> one shared embedding table followed by MLP_Q, MLP_K, MLP_V
    # In both cases a learned position embedding (pos_emb="learned") is added to every stream.
    init: StreamInit = "distinct"
    init_mlp_hidden: int | None = None  # "mlp_based" only; defaults to d_model
    init_activations: tuple[str, str, str] = DEFAULT_INIT_ACTIVATIONS  # "mlp_based" only

    # Initial hidden stream H_0.
    # "zero" -> H_0 = 0 (the paper)
    # "mlp"   -> H_0 = MLP_H(E[x]) (+ wpe), a fourth role MLP on the shared table ("mlp_based" only)
    # "embed" -> H_0 = E^H[x] (+ wpe), a fourth embedding table (the "distinct" counterpart)
    h0: HiddenInit = "zero"
    h0_activation: str = "gelu"  # phi_H of MLP_H
    # Whether the learned position embedding is added to S^Q_0, S^K_0, S^V_0.
    # False (requires h0 != "zero") adds it to H_0 only.
    stream_pos: bool = True
    # Explicit subset of ("h", "q", "k", "v") that receives the learned position
    # embedding; overrides stream_pos. None keeps the stream_pos behavior.
    pos_targets: tuple[str, ...] | None = None

    # Registered names of the transition function T and the cross-head
    # mixing function M (the latter is only used by MHPS-L).
    transition: str = "identity"
    mixing: str = "identity"

    # Options of the MHPS-G transitions T2 and T3 (ignored by the others).
    t2_gate_rank: int = 64  # k, rank of the gate A^r B^r
    t2_gate_bias: float = 2.0  # initial gate bias; sigmoid(2) ~ 0.88 keeps the streams close to pass-through
    t3_alpha: T3Alpha = "dynamic"  # "static": learned per head; "dynamic": token-dependent

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.variant not in ("global", "local"):
            raise ValueError(f"variant must be 'global' or 'local', got {self.variant!r}")
        if self.init not in ("distinct", "mlp_based"):
            raise ValueError(f"init must be 'distinct' or 'mlp_based', got {self.init!r}")
        if self.h0 not in ("zero", "mlp", "embed"):
            raise ValueError(f"h0 must be 'zero', 'mlp', or 'embed', got {self.h0!r}")
        if self.h0 == "mlp" and self.init != "mlp_based":
            raise ValueError("h0='mlp' reads the shared embedding table and requires init='mlp_based'")
        if self.h0_activation not in INIT_ACTIVATIONS:
            raise ValueError(f"unknown h0_activation {self.h0_activation!r}; choose from {list(INIT_ACTIVATIONS)}")
        if not self.stream_pos and self.h0 == "zero":
            raise ValueError("stream_pos=False puts positions only into H_0 and requires h0 != 'zero'")
        if self.pos_targets is not None:
            self.pos_targets = tuple(self.pos_targets)
            if not self.pos_targets or set(self.pos_targets) - {"h", "q", "k", "v"}:
                raise ValueError(f"pos_targets must be a non-empty subset of h, q, k, v; got {self.pos_targets}")
            if "h" in self.pos_targets and self.h0 == "zero":
                raise ValueError("pos_targets with 'h' requires h0 != 'zero'")
            if self.pos_emb != "learned":
                raise ValueError("pos_targets selects where the learned position table goes; use pos_emb='learned'")
        if self.t2_gate_rank < 1:
            raise ValueError(f"t2_gate_rank must be positive, got {self.t2_gate_rank}")
        if self.t3_alpha not in ("static", "dynamic"):
            raise ValueError(f"t3_alpha must be 'static' or 'dynamic', got {self.t3_alpha!r}")
        self.init_activations = tuple(self.init_activations)
        if len(self.init_activations) != 3:
            raise ValueError("init_activations must contain one activation per role (Q, K, V)")
        unknown = set(self.init_activations) - set(INIT_ACTIVATIONS)
        if unknown:
            raise ValueError(f"unknown activations {sorted(unknown)}; choose from {list(INIT_ACTIVATIONS)}")

    @property
    def position_targets(self) -> frozenset[str]:
        """Initial streams that receive the learned position embedding."""
        if self.pos_targets is not None:
            return frozenset(self.pos_targets)
        targets = {"q", "k", "v"} if self.stream_pos else set()
        return frozenset(targets | ({"h"} if self.h0 != "zero" else set()))

    @property
    def headwise_ffn_hidden_dim(self) -> int:
        """Per-head MLP hidden size in MHPS-L (ffn_mult * d).

        The global MLP width is split evenly across heads, so the total number
        of MLP hidden units matches the baseline.
        """
        return self.ffn_hidden_dim // self.n_heads
