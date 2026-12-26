"""M4: dense cross-head mixing (upper-bound ablation)."""

from __future__ import annotations

from torch import Tensor, nn

from ..config import MHPSConfig
from .base import Mixing, register_mixing


@register_mixing("m4")
class DenseMixing(Mixing):
    """M4: (H_{l,1}, ..., H_{l,N}) = H̄_l + Concat_i(H̄_{l,i}) W^M_l, W^M_l in R^{D x D}.

    W^M starts at zero, so M4 is the identity map at initialization. Its D^2
    parameters per layer allow unrestricted mixing across heads.
    """

    def __init__(self, config: MHPSConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)  # W^M
        self.proj.zero_init = True  # read by CausalLM.post_init

    def forward(self, h_bar: Tensor) -> Tensor:
        return h_bar + self.proj(h_bar.flatten(2)).view_as(h_bar)
