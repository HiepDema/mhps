"""T-L: per-head transition of MHPS-L."""

from __future__ import annotations

import torch
from torch import Tensor

from ..config import MHPSConfig
from ..layers import HeadwiseLinear, build_norm
from ..state import AttentionStreams
from .base import Transition, register_transition


@register_transition("tl")
class PerHeadTransition(Transition):
    """T-L: X_{l-1,i} = Norm([S^Q_{l-1,i} | S^K_{l-1,i} | S^V_{l-1,i} | H_{l-1,i}]) in R^{4d},
    [Δ^Q | Δ^K | Δ^V]_{l,i} = X_{l-1,i} W_{l,i} with W_{l,i} in R^{4d x 3d}, and S^r_{l,i} = S^r_{l-1,i} + Δ^r_{l,i}.

    Head i reads only its own four streams; all heads are one batched GEMM.
    """

    variants = ("local",)

    def __init__(self, config: MHPSConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        n_heads, head_dim = config.n_heads, config.head_dim
        self.ln_1 = build_norm((n_heads, 4 * head_dim), config)
        self.c_attn = HeadwiseLinear(n_heads, 4 * head_dim, 3 * head_dim, bias=config.bias)

    def forward(self, p_prev: AttentionStreams, h_prev: Tensor) -> AttentionStreams:
        x = self.ln_1(torch.cat((*p_prev, h_prev), dim=-1))  # (B, T, N, 4d)
        delta = self.c_attn(x).chunk(3, dim=-1)
        return AttentionStreams(*(s + d for s, d in zip(p_prev, delta)))
