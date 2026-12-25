"""Multi-Head Persistent Streams (MHPS)."""

from .baselines import GPT2Model
from .config import BaseLMConfig, GPT2Config, MHPSConfig
from .mixing import Mixing, register_mixing
from .model import MHPSModel
from .modeling import CausalLM, CausalLMOutput
from .presets import PRESETS
from .state import AttentionStreams
from .transitions import Transition, register_transition

__all__ = [
    "PRESETS",
    "AttentionStreams",
    "BaseLMConfig",
    "CausalLM",
    "CausalLMOutput",
    "GPT2Config",
    "GPT2Model",
    "MHPSConfig",
    "MHPSModel",
    "Mixing",
    "Transition",
    "register_mixing",
    "register_transition",
]
