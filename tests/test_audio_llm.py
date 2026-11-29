import pytest
import torch

from data_prep.instruction_dataset import AudioInstructionExample
from models.audio_llm.qwen2_audio import (
    mask_response_labels,
    response_token_log_probs,
)


def test_mask_response_labels_keeps_only_assistant_response() -> None:
    full_ids = torch.tensor([[10, 11, 12, 20, 21, 0]])
    full_mask = torch.tensor([[1, 1, 1, 1, 1, 0]])
    prompt_ids = torch.tensor([[10, 11, 12]])
    prompt_mask = torch.tensor([[1, 1, 1]])

    labels = mask_response_labels(full_ids, full_mask, prompt_ids, prompt_mask)

    assert labels.tolist() == [[-100, -100, -100, 20, 21, -100]]


def test_mask_response_labels_rejects_changed_prompt_prefix() -> None:
    with pytest.raises(ValueError, match="prompt prefix"):
        mask_response_labels(
            torch.tensor([[10, 99, 20]]),
            torch.ones(1, 3, dtype=torch.long),
            torch.tensor([[10, 11]]),
            torch.ones(1, 2, dtype=torch.long),
        )


def test_response_log_prob_ignores_prompt_and_supports_length_normalization() -> None:
    logits = torch.zeros(1, 5, 4, requires_grad=True)
    labels = torch.tensor([[-100, -100, 1, 2, 3]])
    preferred = torch.tensor(
        [[[0.0, 0.0, 0.0, 0.0],
          [0.0, 3.0, 0.0, 0.0],
          [0.0, 0.0, 2.0, 0.0],
          [0.0, 0.0, 0.0, 1.0],
          [0.0, 0.0, 0.0, 0.0]]]
    )
    logits = logits + preferred

    total = response_token_log_probs(logits, labels, length_normalize=False)
    mean = response_token_log_probs(logits, labels, length_normalize=True)

    assert total.requires_grad is True
    assert torch.allclose(mean, total / 3)
    total.sum().backward()


def test_instruction_example_validates_task_and_serializes_entities() -> None:
    example = AudioInstructionExample(
        sample_id="sample-1",
        audio=[0.0, 0.1],
        instruction="Preserve the entity exactly.",
        response="Andrew Chen.",
        reference="andrew chen",
        task_type="entity_preservation",
        entities=("Andrew Chen",),
    )

    assert example.as_record()["entities"] == ["Andrew Chen"]
    with pytest.raises(ValueError, match="Unsupported task_type"):
        AudioInstructionExample(
            sample_id="sample-2",
            audio=[],
            instruction="Transcribe.",
            response="hello",
            reference="hello",
            task_type="unknown",
        )
