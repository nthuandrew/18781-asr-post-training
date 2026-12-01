import json

import numpy as np
import pytest
import soundfile

from data_prep.audio_preference_data import build_controlled_preference
from data_prep.instruction_dataset import (
    HFAudioInstructionDataset,
    InstructionDatasetConfig,
)
from evaluation.spoken_qa_metrics import normalize_answer, spoken_qa_metrics
from experiments.audio_llm.grpo import RewardConfig, reward_candidate
from experiments.audio_llm.sft import load_config as load_sft_config


def test_spoken_qa_normalization_and_alias_metrics() -> None:
    metrics = spoken_qa_metrics("The Denver Broncos.", ["Denver Broncos", "Broncos"])

    assert normalize_answer("The Denver Broncos.") == "denver broncos"
    assert metrics["answer_exact_match"] == 1.0
    assert metrics["answer_f1"] == 1.0
    assert metrics["unsupported_answer_rate"] == 0.0


def test_spoken_qa_manifest_never_puts_context_in_instruction(tmp_path) -> None:
    audio_path = tmp_path / "passage.wav"
    soundfile.write(audio_path, np.zeros(1600, dtype=np.float32), 16_000)
    row = {
        "id": "qa-1",
        "source_id": "test:0:0",
        "audio_path": audio_path.name,
        "question": "Who won?",
        "answers": ["Denver Broncos", "the Broncos"],
        "context": "SECRET TRANSCRIPT",
        "hard_negative": "Carolina Panthers",
        "duration_seconds": 0.1,
    }
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    dataset = HFAudioInstructionDataset(
        InstructionDatasetConfig(
            format="spoken_qa_manifest",
            path=str(manifest),
            subset=None,
            task_types=("spoken_qa",),
            instruction_split="eval",
        )
    )

    example = dataset[0]

    assert example.response == "Denver Broncos"
    assert example.metadata["answers"] == ["Denver Broncos", "the Broncos"]
    assert "Who won?" in example.instruction
    assert "SECRET TRANSCRIPT" not in example.instruction
    assert example.audio.shape == (1600,)


def test_spoken_qa_preference_and_reward_favor_supported_answer(tmp_path) -> None:
    audio_path = tmp_path / "passage.wav"
    soundfile.write(audio_path, np.zeros(1600, dtype=np.float32), 16_000)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "id": "qa-1",
                "source_id": "test:0:0",
                "audio_path": audio_path.name,
                "question": "Who won?",
                "answers": ["Denver Broncos"],
                "hard_negative": "Carolina Panthers",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    example = HFAudioInstructionDataset(
        InstructionDatasetConfig(
            format="spoken_qa_manifest",
            path=str(manifest),
            subset=None,
            task_types=("spoken_qa",),
        )
    )[0]
    pair = build_controlled_preference(example)
    good, _ = reward_candidate(
        task_type="spoken_qa",
        reference=example.reference,
        target=example.response,
        prediction="Denver Broncos",
        entities=(),
        answer_aliases=("Denver Broncos",),
        config=RewardConfig(),
    )
    bad, _ = reward_candidate(
        task_type="spoken_qa",
        reference=example.reference,
        target=example.response,
        prediction="Carolina Panthers won the game yesterday",
        entities=(),
        answer_aliases=("Denver Broncos",),
        config=RewardConfig(),
    )

    assert pair.chosen == "Denver Broncos"
    assert pair.rejected == "Carolina Panthers"
    assert pair.error_type == "wrong_answer"
    assert good > bad


def test_spoken_qa_sft_config_selects_qwen25_omni() -> None:
    config = load_sft_config(
        "configs/audio_llm/qwen25_omni_spoken_qa_sft_smoke.yaml"
    )

    assert config.model.family == "qwen2_5_omni"
    assert config.model.name == "Qwen/Qwen2.5-Omni-3B"
    assert config.dataset.format == "spoken_qa_manifest"
    assert config.dataset.task_types == ("spoken_qa",)
    assert config.training.steps == 10
