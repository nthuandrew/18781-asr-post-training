"""Qwen2.5-Omni Thinker wrapper for audio-conditioned text generation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

from .base import AudioLLMInterface
from .qwen2_audio import mask_response_labels, response_token_log_probs

try:
    from transformers import (
        BitsAndBytesConfig,
        Qwen2_5OmniForConditionalGeneration,
        Qwen2_5OmniProcessor,
    )
except ImportError:  # pragma: no cover - optional dependency
    BitsAndBytesConfig = None
    Qwen2_5OmniForConditionalGeneration = None
    Qwen2_5OmniProcessor = None


DEFAULT_SYSTEM_PROMPT = (
    "You are a careful audio assistant. Answer using information supported by "
    "the supplied audio and follow the requested output format."
)


class Qwen2_5OmniWrapper(AudioLLMInterface):
    """Retain the Omni Thinker only; speech output is intentionally disabled."""

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2.5-Omni-3B",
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
            if Qwen2_5OmniProcessor is None:
                raise ImportError("Transformers with Qwen2.5-Omni support is required")
            processor = Qwen2_5OmniProcessor.from_pretrained(model_name_or_path)
        self.processor = processor
        self.system_prompt = system_prompt
        self.dtype = self._resolve_dtype(dtype)

        if model is None:
            if Qwen2_5OmniForConditionalGeneration is None:
                raise ImportError("Transformers with Qwen2.5-Omni support is required")
            load_kwargs: dict[str, Any] = {
                "dtype": self.dtype,
                "attn_implementation": "sdpa",
            }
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
            full_model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                model_name_or_path, **load_kwargs
            )
            full_model.disable_talker()
            model = full_model.thinker
        self.model = model

        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is not None:
            tokenizer.padding_side = "right"
        if freeze_audio_encoder:
            audio_tower = getattr(getattr(self.model, "model", None), "audio_tower", None)
            if audio_tower is not None:
                audio_tower.requires_grad_(False)

        if device is None:
            device = getattr(self.model, "device", None) or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        self.device = torch.device(device)
        if not load_in_4bit and hasattr(self.model, "to"):
            self.model.to(self.device)

    @staticmethod
    def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
        if isinstance(dtype, torch.dtype):
            return dtype
        try:
            return {
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }[dtype]
        except KeyError as error:
            raise ValueError(f"Unsupported dtype: {dtype!r}") from error

    @property
    def sampling_rate(self) -> int:
        feature_extractor = getattr(self.processor, "feature_extractor", None)
        if feature_extractor is None:
            feature_extractor = self.processor.audio_processor
        return int(feature_extractor.sampling_rate)

    def _messages(
        self, instruction: str, target: str | None = None, *, include_audio: bool = True
    ) -> list[dict[str, Any]]:
        content: list[dict[str, str]] = []
        if include_audio:
            content.append({"type": "audio", "audio": "placeholder.wav"})
        content.append({"type": "text", "text": instruction})
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": content},
        ]
        if target is not None:
            messages.append(
                {"role": "assistant", "content": [{"type": "text", "text": target}]}
            )
        return messages

    def _render(
        self, instruction: str, target: str | None = None, *, include_audio: bool = True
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
            raise ValueError("Audio, instruction, and target batches must align")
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

    def generate(self, audio: Any, instruction: str, **kwargs: Any) -> str:
        return self.generate_candidates(audio, instruction, 1, **kwargs)[0]

    def generate_candidates(
        self,
        audio: Any,
        instruction: str,
        num_candidates: int,
        **kwargs: Any,
    ) -> list[str]:
        if num_candidates <= 0:
            raise ValueError("num_candidates must be positive")
        inputs = self._process([self._render(instruction)], [audio])
        generation_kwargs = {
            "max_new_tokens": 64,
            "do_sample": False,
            "num_return_sequences": num_candidates,
            **kwargs,
        }
        with torch.no_grad():
            generated = self.model.generate(**inputs, **generation_kwargs)
        response_ids = generated[:, inputs["input_ids"].shape[1] :]
        return [
            response.strip()
            for response in self.processor.batch_decode(
            response_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
            )
        ]

    def generate_text_only(self, instruction: str, **kwargs: Any) -> str:
        inputs = self.processor(
            text=[self._render(instruction, include_audio=False)],
            return_tensors="pt",
            padding=True,
        )
        inputs = self._to_device(inputs)
        generation_kwargs = {"max_new_tokens": 64, "do_sample": False, **kwargs}
        with torch.no_grad():
            generated = self.model.generate(**inputs, **generation_kwargs)
        response_ids = generated[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(
            response_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

    def sft_loss(self, audio: Any, instruction: str, target: str) -> torch.Tensor:
        return self.sft_batch_loss([audio], [instruction], [target])

    def sft_batch_loss(
        self,
        audios: Sequence[Any],
        instructions: Sequence[str],
        targets: Sequence[str],
    ) -> torch.Tensor:
        inputs, labels = self._labeled_batch_many(audios, instructions, targets)
        outputs = self.model(**inputs, labels=labels, use_cache=False)
        if outputs.loss is None:
            raise RuntimeError("Qwen2.5-Omni Thinker did not return an SFT loss")
        return outputs.loss

    def sequence_log_probs(
        self,
        audio: Any,
        instruction: str,
        candidates: Sequence[str],
        *,
        length_normalize: bool = True,
    ) -> torch.Tensor:
        if not candidates:
            raise ValueError("At least one candidate is required")
        inputs, labels = self._labeled_batch_many(
            [audio] * len(candidates),
            [instruction] * len(candidates),
            candidates,
        )
        outputs = self.model(**inputs, use_cache=False)
        return response_token_log_probs(
            outputs.logits, labels, length_normalize=length_normalize
        )
