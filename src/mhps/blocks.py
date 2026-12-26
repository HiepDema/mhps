"""MHPS layers for the global (MHPS-G) and local (MHPS-L) variants.

Residual output projections are named ``c_proj`` (as in GPT-2) so that they
receive the scaled GPT-2 initialization.
"""

from __future__ import annotations

from torch import Tensor, nn

from .config import MHPSConfig
from .layers import MLP, HeadwiseLinear, HeadwiseMLP, StreamAttention, build_norm
from .mixing import build_mixing
from .state import AttentionStreams
from .transitions import build_transition


class MHPSGlobalBlock(nn.Module):
    """One MHPS-G layer: (P_{l-1}, H_{l-1}) -> (P_l, H_l), H of shape (B, T, D).

    1. P_l = T_l(P_{l-1}, H_{l-1})
    2. A_l = Concat_i A_{l,i}                       (per-head attention, scale 1/sqrt(d))
    3. H̃_l = H_{l-1} + A_l W^O_l,                  W^O_l in R^{D x D}
    4. H_l = H̃_l + MLP_l(LN(H̃_l))
    """

    def __init__(self, config: MHPSConfig, layer_idx: int) -> None:
        super().__init__()
        d_model = config.d_model
        self.transition = build_transition(config, layer_idx)
        self.attn = StreamAttention(config)
        self.c_proj = nn.Linear(d_model, d_model, bias=config.bias)  # W^O
        self.ln_2 = build_norm(d_model, config)
        self.mlp = MLP(d_model, config.ffn_hidden_dim, bias=config.bias, gated=config.mlp == "swiglu")
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, p_prev: AttentionStreams, h_prev: Tensor) -> tuple[AttentionStreams, Tensor]:
        p = self.transition(p_prev, h_prev)
        a = self.attn(p).flatten(2)  # (B, T, N, d) -> (B, T, D)
        h = h_prev + self.dropout(self.c_proj(a))
        h = h + self.dropout(self.mlp(self.ln_2(h)))
        return p, h


class MHPSLocalBlock(nn.Module):
    """One MHPS-L layer: (P_{l-1}, H_{l-1}) -> (P_l, H_l), H of shape (B, T, N, d).

    1. P_{l,i} = T_{l,i}(P_{l-1,i}, H_{l-1,i})
    2. A_{l,i}                                      (per-head attention, scale 1/sqrt(d))
    3. H̃_{l,i} = H_{l-1,i} + A_{l,i} W^O_{l,i},    W^O_{l,i} in R^{d x d}
    4. H̄_{l,i} = H̃_{l,i} + MLP_{l,i}(LN(H̃_{l,i}))
    5. (H_{l,1}, ..., H_{l,N}) = M_l(H̄_{l,1}, ..., H̄_{l,N})
    """

    def __init__(self, config: MHPSConfig, layer_idx: int) -> None:
        super().__init__()
        n_heads, head_dim = config.n_heads, config.head_dim
        self.transition = build_transition(config, layer_idx)
        self.attn = StreamAttention(config)
        self.c_proj = HeadwiseLinear(n_heads, head_dim, head_dim, bias=config.bias)  # W^O_{l,i}
        self.ln_2 = build_norm((n_heads, head_dim), config)
        self.mlp = HeadwiseMLP(
            n_heads, head_dim, config.headwise_ffn_hidden_dim, bias=config.bias, gated=config.mlp == "swiglu"
        )
        self.mixing = build_mixing(config, layer_idx)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, p_prev: AttentionStreams, h_prev: Tensor) -> tuple[AttentionStreams, Tensor]:
        p = self.transition(p_prev, h_prev)
        a = self.attn(p)  # (B, T, N, d)
        h = h_prev + self.dropout(self.c_proj(a))
        h_bar = h + self.dropout(self.mlp(self.ln_2(h)))
        return p, self.mixing(h_bar)
