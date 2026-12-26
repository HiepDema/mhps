"""Normalization layers."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import BaseLMConfig


class LayerNorm(nn.Module):
    """LayerNorm over the last dimension with an optional bias (GPT-2 style).

    ``shape`` is the shape of the affine parameters. Use ``d_model`` for a
    global norm (identical to GPT-2's LayerNorm), or ``(n_heads, head_dim)`` to
    normalize each head over its own d channels with per-head affine params.
    """

    def __init__(self, shape: int | tuple[int, ...], eps: float = 1e-5, bias: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        if self.weight.ndim == 1:
            return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)
        x = F.layer_norm(x, (x.shape[-1],), eps=self.eps) * self.weight
        return x if self.bias is None else x + self.bias


class RMSNorm(nn.Module):
    """RMSNorm over the last dimension (LLaMA style): x / rms(x) * weight, no bias.

    ``shape`` has the same meaning as in ``LayerNorm``. The statistics are
    computed in float32, as in LLaMA.
    """

    def __init__(self, shape: int | tuple[int, ...], eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(shape))

    def forward(self, x: Tensor) -> Tensor:
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return x32.type_as(x) * self.weight


def build_norm(shape: int | tuple[int, ...], config: BaseLMConfig) -> nn.Module:
    """The norm selected by ``config.norm`` (biases follow ``config.bias``; RMSNorm has none)."""
    if config.norm == "rmsnorm":
        return RMSNorm(shape, eps=config.norm_eps)
    return LayerNorm(shape, eps=config.norm_eps, bias=config.bias)
