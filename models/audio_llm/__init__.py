"""Wrappers for instruction-conditioned audio language models."""

from .base import AudioLLMInterface
from .qwen2_audio import Qwen2AudioWrapper

__all__ = ["AudioLLMInterface", "Qwen2AudioWrapper"]
