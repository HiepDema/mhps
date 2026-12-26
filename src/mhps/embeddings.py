"""Stream initialization: token ids -> initial attention streams P_0.

As in GPT-2, a learned position embedding wpe is added to the token
representation. In MHPS a single wpe table is shared and added to each of
S^Q_0, S^K_0, and S^V_0, followed by the GPT-2 embedding dropout. With
pos_emb="rope" there is no wpe (S^r_0 is the token term alone) and position
enters through the attention instead.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .config import MHPSConfig
from .state import AttentionStreams

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
}


class _StreamEmbedding(nn.Module):
    """Adds position embeddings and dropout, then splits each stream into heads."""

    def __init__(self, config: MHPSConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.max_seq_len = config.max_seq_len
        self.wpe = nn.Embedding(config.max_seq_len, config.d_model) if config.pos_emb == "learned" else None
        self.drop = nn.Dropout(config.dropout)

    def _to_streams(self, q: Tensor, k: Tensor, v: Tensor) -> AttentionStreams:
        seq_len = q.shape[1]
        if seq_len > self.max_seq_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")
        if self.wpe is not None:
            pos_emb = self.wpe(torch.arange(seq_len, device=q.device))  # (T, D)
            q, k, v = q + pos_emb, k + pos_emb, v + pos_emb
        # (B, T, D) -> (B, T, N, d): N contiguous d-dimensional segments.
        q, k, v = (self.drop(s).unflatten(-1, (self.n_heads, -1)) for s in (q, k, v))
        return AttentionStreams(q, k, v)


class DistinctEmbedding(_StreamEmbedding):
    """init="distinct": S^r_{0,t} = E^r[x_t] (+ wpe[t]), with a distinct table E^r per role."""

    def __init__(self, config: MHPSConfig) -> None:
        super().__init__(config)
        self.q = nn.Embedding(config.vocab_size, config.d_model)
        self.k = nn.Embedding(config.vocab_size, config.d_model)
        self.v = nn.Embedding(config.vocab_size, config.d_model)

    def forward(self, input_ids: Tensor) -> AttentionStreams:
        return self._to_streams(self.q(input_ids), self.k(input_ids), self.v(input_ids))


class RoleMLP(nn.Module):
    """MLP_r(e) = phi_r(e W_{r,1} + b_{r,1}) W_{r,2} + b_{r,2}."""

    def __init__(self, dim: int, hidden_dim: int, activation: str) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = _ACTIVATIONS[activation]()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class MLPBasedEmbedding(_StreamEmbedding):
    """init="mlp_based": S^r_{0,t} = MLP_r(E[x_t]) (+ wpe[t]), one shared table and role-specific MLPs."""

    def __init__(self, config: MHPSConfig) -> None:
        super().__init__(config)
        hidden = config.init_mlp_hidden or config.d_model
        act_q, act_k, act_v = config.init_activations
        self.token = nn.Embedding(config.vocab_size, config.d_model)
        self.q = RoleMLP(config.d_model, hidden, act_q)
        self.k = RoleMLP(config.d_model, hidden, act_k)
        self.v = RoleMLP(config.d_model, hidden, act_v)

    def forward(self, input_ids: Tensor) -> AttentionStreams:
        e = self.token(input_ids)
        return self._to_streams(self.q(e), self.k(e), self.v(e))


_STREAM_EMBEDDINGS: dict[str, type[_StreamEmbedding]] = {
    "distinct": DistinctEmbedding,
    "mlp_based": MLPBasedEmbedding,
}


def build_stream_embedding(config: MHPSConfig) -> _StreamEmbedding:
    return _STREAM_EMBEDDINGS[config.init](config)
