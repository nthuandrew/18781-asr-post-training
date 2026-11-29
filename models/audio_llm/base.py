"""Common interface for audio-conditioned language models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence


class AudioLLMInterface(ABC):
    """Minimal operations required by SFT, DPO, and GRPO."""

    @abstractmethod
    def generate(self, audio: Any, instruction: str, **kwargs: Any) -> str:
        """Generate one text response conditioned on audio and an instruction."""

    @abstractmethod
    def sft_loss(self, audio: Any, instruction: str, target: str) -> Any:
        """Return assistant-only teacher-forced loss for one example."""

    @abstractmethod
    def sequence_log_probs(
        self,
        audio: Any,
        instruction: str,
        candidates: Sequence[str],
        *,
        length_normalize: bool = True,
    ) -> Any:
        """Return one response-only sequence log-probability per candidate."""
