"""Base class shared by MHPS and the GPT-2 baseline.

Weight initialization, the language-modeling loss, the final norm, the
LM head, and parameter counting live here so both models use identical code.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch.nn.functional as F
from torch import Tensor, nn

from .config import BaseLMConfig
from .layers import HeadwiseLinear, build_norm


class CausalLMOutput(NamedTuple):
    logits: Tensor  # (B, T, V)
    loss: Tensor | None


class CausalLM(nn.Module):
    """Holds the final norm (ln_f) and a bias-free LM head (not tied).

    Subclasses build their embeddings and blocks in ``__init__``, call
    ``self.post_init()`` at the end, and implement ``hidden_states``.
    """

    def __init__(self, config: BaseLMConfig) -> None:
        super().__init__()
        self.config = config
        self.ln_f = build_norm(config.d_model, config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def post_init(self) -> None:
        """GPT-2 initialization (nanoGPT): N(0, 0.02) for Linear and Embedding
        weights, zero biases, and N(0, 0.02 / sqrt(2L)) for residual projections
        (parameters named ``*c_proj.weight``). Linear layers flagged with
        ``zero_init = True`` start at zero (identity-initialized residual maps)."""
        self.apply(self._init_weights)
        residual_std = self.config.init_std / math.sqrt(2 * self.config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(param, std=residual_std)

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.init_std
        if isinstance(module, (nn.Linear, HeadwiseLinear)):
            if getattr(module, "zero_init", False):
                nn.init.zeros_(module.weight)
            else:
                nn.init.normal_(module.weight, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=std)

    def hidden_states(self, input_ids: Tensor) -> Tensor:
        """Returns the final hidden state H_L of shape (B, T, D)."""
        raise NotImplementedError

    def forward(self, input_ids: Tensor, labels: Tensor | None = None) -> CausalLMOutput:
        """
        Args:
            input_ids: (B, T) token ids.
            labels: optional (B, T) targets aligned with ``input_ids``; they are
                shifted internally for next-token prediction, and -100 is ignored.
        """
        logits = self.lm_head(self.ln_f(self.hidden_states(input_ids)))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].flatten(0, 1),
                labels[:, 1:].flatten(),
                ignore_index=-100,
            )
        return CausalLMOutput(logits=logits, loss=loss)

    def num_parameters(self, exclude_embeddings: bool = False) -> int:
        """Counts parameters; ``exclude_embeddings`` drops token and position tables."""
        params = {id(p): p for p in self.parameters()}
        if exclude_embeddings:
            for module in self.modules():
                if isinstance(module, nn.Embedding):
                    params.pop(id(module.weight), None)
        return sum(p.numel() for p in params.values())
