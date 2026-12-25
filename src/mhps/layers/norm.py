"""Normalization layers."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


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
