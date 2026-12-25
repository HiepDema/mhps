"""Containers for the persistent stream state."""

from __future__ import annotations

from typing import NamedTuple

from torch import Tensor


class AttentionStreams(NamedTuple):
    """Attention streams P_l = (S^Q_l, S^K_l, S^V_l) of all heads.

    Each tensor has shape (B, T, N, d); head ``i`` is ``tensor[:, :, i]``.
    Splitting a D-dimensional stream into heads is a ``view`` into N contiguous
    d-dimensional segments, matching the partition used in the paper.
    """

    q: Tensor
    k: Tensor
    v: Tensor
