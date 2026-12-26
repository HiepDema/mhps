"""Transitions T1-T3: residual read-outs of the hidden stream.

All three read Norm(H_{l-1}) [W^Q | W^K | W^V] with one fused GEMM, mirroring
GPT-2's ln_1 + c_attn, so MHPS-G + T1 is parameter-matched to the baseline
(up to the three per-head stream LayerNorms of the attention).

T1 also has an MHPS-L form, in which head i reads only its own local hidden
stream: S^r_{l,i} = S^r_{l-1,i} + Norm(H_{l-1,i}) W^r_{l,i}, W^r_{l,i} in R^{d x d}
(one batched GEMM over heads). T2 and T3 are MHPS-G only.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..config import MHPSConfig
from ..layers import HeadwiseLinear, build_norm
from ..state import AttentionStreams
from .base import Transition, register_transition


class _ReadOutTransition(Transition):
    """Shared Norm(H_{l-1}) and fused read-out [W^Q | W^K | W^V | extra columns]."""

    variants = ("global",)

    def __init__(self, config: MHPSConfig, layer_idx: int, extra_features: int = 0) -> None:
        super().__init__(config, layer_idx)
        n_heads, head_dim, d_model = config.n_heads, config.head_dim, config.d_model
        if config.variant == "global":
            self.ln_1 = build_norm(d_model, config)
            self.c_attn = nn.Linear(d_model, 3 * d_model + extra_features, bias=config.bias)
        else:  # head i reads only H_{l-1,i}
            self.ln_1 = build_norm((n_heads, head_dim), config)
            self.c_attn = HeadwiseLinear(n_heads, head_dim, 3 * head_dim + extra_features, bias=config.bias)

    def _split_roles(self, u: Tensor) -> Tensor:
        """(B, T, 3D) -> (B, T, 3, N, d); role r, head i is ``[:, :, r, i]``."""
        return u.unflatten(-1, (3, self.config.n_heads, self.config.head_dim))

    def _read_roles(self, h_prev: Tensor) -> Tensor:
        """Norm(H_{l-1}) W^{Q,K,V} as (B, T, 3, N, d), for either variant."""
        u = self.c_attn(self.ln_1(h_prev))
        if self.config.variant == "global":
            return self._split_roles(u)
        return u.unflatten(-1, (3, self.config.head_dim)).movedim(3, 2)  # (B, T, N, 3d) -> (B, T, 3, N, d)


@register_transition("t1")
class ResidualReadTransition(_ReadOutTransition):
    """T1: S^r_{l,i} = S^r_{l-1,i} + [Norm(H_{l-1}) W^r_l]_i (MHPS-G),
    or S^r_{l-1,i} + Norm(H_{l-1,i}) W^r_{l,i} (MHPS-L)."""

    variants = ("global", "local")

    def forward(self, p_prev: AttentionStreams, h_prev: Tensor) -> AttentionStreams:
        u = self._read_roles(h_prev)
        return AttentionStreams(*(s + du for s, du in zip(p_prev, u.unbind(2))))


@register_transition("t2")
class GatedResidualTransition(_ReadOutTransition):
    """T2: S^r_{l,i} = [G^r_l]_i * S^r_{l-1,i} + (1 - [G^r_l]_i) * [U^r_l]_i.

    U^r_l = Norm(H_{l-1}) W^r_l and G^r_l = sigmoid(Norm(H_{l-1}) A^r_l B^r_l + b^r_l),
    with a rank-k gate (``config.t2_gate_rank``). U and A share one GEMM of
    size D x (3D + 3k). The gate bias starts at ``config.t2_gate_bias``.
    """

    def __init__(self, config: MHPSConfig, layer_idx: int) -> None:
        rank = config.t2_gate_rank
        super().__init__(config, layer_idx, extra_features=3 * rank)  # A^Q, A^K, A^V
        self.gate_up = HeadwiseLinear(3, rank, config.d_model, bias=False)  # B^r, one map per role
        # Raw parameter, so post_init keeps the positive initialization.
        self.gate_bias = nn.Parameter(torch.full((3, config.d_model), config.t2_gate_bias))

    def forward(self, p_prev: AttentionStreams, h_prev: Tensor) -> AttentionStreams:
        cfg = self.config
        u, a = self.c_attn(self.ln_1(h_prev)).split([3 * cfg.d_model, 3 * cfg.t2_gate_rank], dim=-1)
        g = torch.sigmoid(self.gate_up(a.unflatten(-1, (3, cfg.t2_gate_rank))) + self.gate_bias)
        g = g.unflatten(-1, (cfg.n_heads, cfg.head_dim))  # (B, T, 3, N, d)
        u = self._split_roles(u)
        return AttentionStreams(
            *(gr * s + (1 - gr) * ur for s, gr, ur in zip(p_prev, g.unbind(2), u.unbind(2)))
        )


@register_transition("t3")
class CrossStreamTransition(_ReadOutTransition):
    """T3: S^r_{l,i} = sum_{r'} alpha^{rr'}_{l,i} S^{r'}_{l-1,i} + [Norm(H_{l-1}) W^r_l]_i.

    ``config.t3_alpha`` selects the 3x3 stream-mixing matrix of each head:
        "static":  a learned alpha_{l,i}, initialized to I_3.
        "dynamic": alpha_{l,i,t} = I_3 + reshape(tanh([Norm(H_{l-1}) W^alpha_l]_{t,i})),
                   W^alpha_l in R^{D x 9N}, initialized to zero.
    Both reduce to T1 at initialization.
    """

    def __init__(self, config: MHPSConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        n_heads = config.n_heads
        # Raw parameters, so post_init keeps the identity / zero initialization.
        if config.t3_alpha == "static":
            self.alpha = nn.Parameter(torch.eye(3).repeat(n_heads, 1, 1))  # (N, 3, 3)
        else:
            self.alpha_proj = nn.Parameter(torch.zeros(config.d_model, 9 * n_heads))  # W^alpha

    def forward(self, p_prev: AttentionStreams, h_prev: Tensor) -> AttentionStreams:
        x = self.ln_1(h_prev)
        u = self._split_roles(self.c_attn(x)).movedim(2, 3)  # (B, T, N, 3, d)
        s = torch.stack(p_prev, dim=3)  # (B, T, N, 3, d)
        if self.config.t3_alpha == "static":
            mixed = torch.einsum("nrs,btnsd->btnrd", self.alpha, s)
        else:
            alpha = torch.tanh(x @ self.alpha_proj).unflatten(-1, (self.config.n_heads, 3, 3))
            alpha = alpha + torch.eye(3, dtype=alpha.dtype, device=alpha.device)
            mixed = torch.einsum("btnrs,btnsd->btnrd", alpha, s)
        return AttentionStreams(*(mixed + u).unbind(3))
