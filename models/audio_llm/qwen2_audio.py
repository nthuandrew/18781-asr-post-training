"""Qwen2-Audio wrapper with response-only loss and log-probability scoring."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Mapping, Sequence

import torch

from .base import AudioLLMInterface

try:
    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        Qwen2AudioForConditionalGeneration,
    )
except ImportError:  # pragma: no cover - optional dependency
    AutoProcessor = None
    BitsAndBytesConfig = None
    Qwen2AudioForConditionalGeneration = None


DEFAULT_SYSTEM_PROMPT = (
    "You are a careful speech transcription assistant. Follow the user's "
    "formatting instruction without adding content unsupported by the audio."
)


def response_token_log_probs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    length_normalize: bool = True,
) -> torch.Tensor:
    """Reduce causal-LM logits to one response-only score per sequence."""
    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError("Expected logits [B, T, V] and labels [B, T]")
    if logits.shape[:2] != labels.shape:
        raise ValueError("Logits and labels must have matching batch/sequence axes")

    shifted_logits = logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    mask = shifted_labels.ne(ignore_index)
    safe_labels = shifted_labels.masked_fill(~mask, 0)
    token_scores = torch.log_softmax(shifted_logits, dim=-1).gather(
        dim=-1, index=safe_labels.unsqueeze(-1)
    ).squeeze(-1)
    sequence_scores = (token_scores * mask).sum(dim=-1)
    if length_normalize:
        sequence_scores = sequence_scores / mask.sum(dim=-1).clamp_min(1)
    return sequence_scores


def mask_response_labels(
    full_input_ids: torch.Tensor,
    full_attention_mask: torch.Tensor,
    prompt_input_ids: torch.Tensor,
    prompt_attention_mask: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Mask system/user/audio/padding tokens, leaving assistant tokens as labels."""
    if full_input_ids.ndim != 2 or prompt_input_ids.ndim != 2:
        raise ValueError("Input IDs must be rank-two batched tensors")
    if full_input_ids.shape[0] != prompt_input_ids.shape[0]:
        raise ValueError("Prompt and full batches must have the same size")

    labels = full_input_ids.clone()
    for index in range(labels.shape[0]):
        prompt_positions = prompt_attention_mask[index].nonzero().flatten()
        full_positions = full_attention_mask[index].nonzero().flatten()
        prompt_length = int(prompt_positions.numel())
        full_length = int(full_positions.numel())
        if prompt_length >= full_length:
            raise ValueError("Assistant target must add at least one token")
        if not torch.equal(
            full_input_ids[index, full_positions[:prompt_length]],
            prompt_input_ids[index, prompt_positions],
        ):
            raise ValueError("Rendered assistant target does not preserve the prompt prefix")
        labels[index].fill_(ignore_index)
        response_positions = full_positions[prompt_length:]
        labels[index, response_positions] = full_input_ids[index, response_positions]
    return labels


class Qwen2AudioWrapper(AudioLLMInterface):
    """Audio-plus-instruction text generation and scoring for Qwen2-Audio."""

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2-Audio-7B-Instruct",
        *,
        processor: Any | None = None,
        model: Any | None = None,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype = "bfloat16",
        load_in_4bit: bool = False,
        freeze_audio_encoder: bool = True,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        if processor is None:
            if AutoProcessor is None:
                raise ImportError("transformers with Qwen2-Audio support is required")
            processor = AutoProcessor.from_pretrained(model_name_or_path)
        self.processor = processor
        self.system_prompt = system_prompt
        self.dtype = self._resolve_dtype(dtype)

        if model is None:
            if Qwen2AudioForConditionalGeneration is None:
                raise ImportError("transformers with Qwen2-Audio support is required")
            load_kwargs: dict[str, Any] = {"dtype": self.dtype}
            if load_in_4bit:
                if BitsAndBytesConfig is None:
                    raise ImportError("bitsandbytes support is required for 4-bit loading")
                load_kwargs.update(
                    {
                        "device_map": "auto",
                        "quantization_config": BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=self.dtype,
                            bnb_4bit_use_double_quant=True,
                        ),
                    }
                )
            model = Qwen2AudioForConditionalGeneration.from_pretrained(
                model_name_or_path, **load_kwargs
            )
        self.model = model

        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "right"
        if freeze_audio_encoder:
            audio_tower = getattr(getattr(self.model, "model", None), "audio_tower", None)
            if audio_tower is not None:
                audio_tower.requires_grad_(False)

        if device is None:
            model_device = getattr(self.model, "device", None)
            device = model_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        if not load_in_4bit and hasattr(self.model, "to"):
            self.model.to(self.device)

    @staticmethod
    def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
        if isinstance(dtype, torch.dtype):
            return dtype
        choices = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        try:
            return choices[dtype]
        except KeyError as error:
            raise ValueError(f"Unsupported dtype: {dtype!r}") from error

    @property
    def sampling_rate(self) -> int:
        return int(self.processor.feature_extractor.sampling_rate)

    def _messages(
        self,
        instruction: str,
        target: str | None = None,
        *,
        include_audio: bool = True,
    ) -> list[dict[str, Any]]:
        user_content: list[dict[str, str]] = []
        if include_audio:
            user_content.append({"type": "audio"})
        user_content.append({"type": "text", "text": instruction})
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": user_content,
            },
        ]
        if target is not None:
            messages.append({"role": "assistant", "content": target})
        return messages

    def _render(
        self,
        instruction: str,
        target: str | None = None,
        *,
        include_audio: bool = True,
    ) -> str:
        return self.processor.apply_chat_template(
            self._messages(instruction, target, include_audio=include_audio),
            add_generation_prompt=target is None,
            tokenize=False,
        )

    def _to_device(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        if hasattr(inputs, "to"):
            return inputs.to(self.device)
        return {
            key: value.to(self.device) if torch.is_tensor(value) else value
            for key, value in inputs.items()
        }

    def _process(self, texts: Sequence[str], audios: Sequence[Any]) -> Mapping[str, Any]:
        inputs = self.processor(
            text=list(texts),
            audio=list(audios),
            sampling_rate=self.sampling_rate,
            return_tensors="pt",
            padding=True,
        )
        return self._to_device(inputs)

    def _labeled_batch_many(
        self,
        audios: Sequence[Any],
        instructions: Sequence[str],
        targets: Sequence[str],
    ) -> tuple[Mapping[str, Any], torch.Tensor]:
        if not audios or not (len(audios) == len(instructions) == len(targets)):
            raise ValueError("Audio, instruction, and target batches must be non-empty and aligned")
        prompts = [self._render(instruction) for instruction in instructions]
        full_texts = [
            self._render(instruction, target)
            for instruction, target in zip(instructions, targets)
        ]
        prompt_inputs = self._process(prompts, audios)
        full_inputs = self._process(full_texts, audios)
        labels = mask_response_labels(
            full_inputs["input_ids"],
            full_inputs["attention_mask"],
            prompt_inputs["input_ids"],
            prompt_inputs["attention_mask"],
        )
        return full_inputs, labels

    def _labeled_batch(
        self, audio: Any, instruction: str, targets: Sequence[str]
    ) -> tuple[Mapping[str, Any], torch.Tensor]:
        if not targets:
            raise ValueError("At least one target is required")
        audio_batch = [audio] * len(targets)
        return self._labeled_batch_many(
            audio_batch,
            [instruction] * len(targets),
            targets,
        )

    def generate(self, audio: Any, instruction: str, **kwargs: Any) -> str:
        prompt = self._render(instruction)
        inputs = self._process([prompt], [audio])
        generation_kwargs = {"max_new_tokens": 128, "do_sample": False, **kwargs}
        context = torch.no_grad() if hasattr(torch, "no_grad") else nullcontext()
        with context:
            generated = self.model.generate(**inputs, **generation_kwargs)
        prompt_length = inputs["input_ids"].shape[1]
        response_ids = generated[:, prompt_length:]
        return self.processor.batch_decode(
            response_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

    def generate_text_only(self, instruction: str, **kwargs: Any) -> str:
        """Generate without an audio placeholder for an acoustic-reliance ablation."""
        prompt = self._render(instruction, include_audio=False)
        inputs = self.processor(
            text=[prompt], return_tensors="pt", padding=True
        )
        inputs = self._to_device(inputs)
        generation_kwargs = {"max_new_tokens": 128, "do_sample": False, **kwargs}
        with torch.no_grad():
            generated = self.model.generate(**inputs, **generation_kwargs)
        response_ids = generated[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(
            response_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

    def sft_loss(self, audio: Any, instruction: str, target: str) -> torch.Tensor:
        inputs, labels = self._labeled_batch(audio, instruction, [target])
        outputs = self.model(**inputs, labels=labels, use_cache=False)
        if outputs.loss is None:
            raise RuntimeError("Qwen2-Audio did not return an SFT loss")
        return outputs.loss

    def sft_batch_loss(
        self,
        audios: Sequence[Any],
        instructions: Sequence[str],
        targets: Sequence[str],
    ) -> torch.Tensor:
        inputs, labels = self._labeled_batch_many(audios, instructions, targets)
        outputs = self.model(**inputs, labels=labels, use_cache=False)
        if outputs.loss is None:
            raise RuntimeError("Qwen2-Audio did not return an SFT loss")
        return outputs.loss

    def sequence_log_probs(
        self,
        audio: Any,
        instruction: str,
        candidates: Sequence[str],
        *,
        length_normalize: bool = True,
    ) -> torch.Tensor:
        inputs, labels = self._labeled_batch(audio, instruction, candidates)
        outputs = self.model(**inputs, use_cache=False)
        return response_token_log_probs(
            outputs.logits,
            labels,
            length_normalize=length_normalize,
        )
