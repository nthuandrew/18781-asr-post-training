"""Wrappers for instruction-conditioned audio language models."""

from .base import AudioLLMInterface
from .qwen2_audio import Qwen2AudioWrapper
from .qwen2_5_omni import Qwen2_5OmniWrapper


def build_audio_llm_wrapper(family: str, *args, **kwargs):
    if family == "qwen2_audio":
        return Qwen2AudioWrapper(*args, **kwargs)
    if family == "qwen2_5_omni":
        return Qwen2_5OmniWrapper(*args, **kwargs)
    raise ValueError(f"Unsupported Audio LLM family: {family!r}")


__all__ = [
    "AudioLLMInterface",
    "Qwen2AudioWrapper",
    "Qwen2_5OmniWrapper",
    "build_audio_llm_wrapper",
]
