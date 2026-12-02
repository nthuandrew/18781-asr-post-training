"""Common interface for audio-conditioned language models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence


class AudioLLMInterface(ABC):
    """Minimal operations required by SFT, DPO, and GRPO."""

    @abstractmethod
    def generate(self, audio: Any, instruction: str, **kwargs: Any) -> str:
        """Generate one text response conditioned on audio and an instruction."""

    def generate_candidates(
        self,
        audio: Any,
        instruction: str,
        num_candidates: int,
        **kwargs: Any,
    ) -> list[str]:
        """Generate candidates together when supported, otherwise sequentially."""
        if num_candidates <= 0:
            raise ValueError("num_candidates must be positive")
        return [
            self.generate(audio, instruction, **kwargs)
            for _ in range(num_candidates)
        ]

    @abstractmethod
    def sft_loss(self, audio: Any, instruction: str, target: str) -> Any:
        """Return assistant-only teacher-forced loss for one example."""

    def sft_batch_loss(
        self,
        audios: Sequence[Any],
        instructions: Sequence[str],
        targets: Sequence[str],
    ) -> Any:
        """Return assistant-only teacher-forced loss for a heterogeneous batch."""
        if not (len(audios) == len(instructions) == len(targets) == 1):
            raise NotImplementedError("This backend does not implement batched SFT")
        return self.sft_loss(audios[0], instructions[0], targets[0])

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
