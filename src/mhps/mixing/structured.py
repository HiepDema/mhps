"""M1-M3: cross-head mixing functions of MHPS-L, all the identity at initialization."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import MHPSConfig
from ..layers import HeadwiseLinear
from .base import Mixing, register_mixing


@register_mixing("m1")
class HeadMatrixMixing(Mixing):
    """M1: H_{l,i} = sum_j beta_{l,ij} H̄_{l,j}, beta_l in R^{N x N} initialized to I_N.

    N^2 parameters; channel c of one head only reaches channel c of another.
    """

    def __init__(self, config: MHPSConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        self.beta = nn.Parameter(torch.eye(config.n_heads))  # raw parameter, so post_init keeps I_N

    def forward(self, h_bar: Tensor) -> Tensor:
        return torch.einsum("ij,btjd->btid", self.beta.to(h_bar.dtype), h_bar)


@register_mixing("m2")
class ChannelShuffleMixing(Mixing):
    """M2: H_{l,i} = H̄_{l,i} + (Π H̄_l)_i W^M_{l,i}, W^M_{l,i} in R^{d x d} initialized to zero.

    Π splits every head into N groups of d/N channels and hands group i of
    head j to head i, so after the shuffle each head holds channels of every
    head. Requires N | d.
    """

    def __init__(self, config: MHPSConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        if config.head_dim % config.n_heads != 0:
            raise ValueError(f"M2 needs n_heads ({config.n_heads}) to divide head_dim ({config.head_dim})")
        self.proj = HeadwiseLinear(config.n_heads, config.head_dim, config.head_dim, bias=config.bias)
        self.proj.zero_init = True  # read by CausalLM.post_init

    def forward(self, h_bar: Tensor) -> Tensor:
        n = self.config.n_heads
        # (B, T, N_j, N_g, d/N) -> (B, T, N_g, N_j, d/N): position (i, j) holds group i of head j.
        shuffled = h_bar.unflatten(-1, (n, -1)).transpose(2, 3).flatten(-2)
        return h_bar + self.proj(shuffled)


@register_mixing("m3")
class HeadAttentionMixing(Mixing):
    """M3: at every token, the N local states attend to each other (no mask):
    h_t = h̄_t + Softmax((h̄_t W^q)(h̄_t W^k)^T / sqrt(d)) h̄_t W^v, h̄_t in R^{N x d}.

    W^q, W^k, W^v in R^{d x d} are shared across heads, and W^v starts at zero.
    Attention is only across heads at the same position, so causality holds.
    """

    def __init__(self, config: MHPSConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        d = config.head_dim
        self.q = nn.Linear(d, d, bias=config.bias)
        self.k = nn.Linear(d, d, bias=config.bias)
        self.v = nn.Linear(d, d, bias=config.bias)
        self.v.zero_init = True  # read by CausalLM.post_init

    def forward(self, h_bar: Tensor) -> Tensor:
        # SDPA over the head axis: batch dims (B, T), sequence N, features d.
        return h_bar + F.scaled_dot_product_attention(self.q(h_bar), self.k(h_bar), self.v(h_bar))
