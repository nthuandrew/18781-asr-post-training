"""Run Qwen2-Audio inference, SFT-loss, and sequence-score smoke checks."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
import yaml
from datasets import Audio, load_dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.audio_llm import Qwen2AudioWrapper


def load_example(config: dict[str, Any]) -> tuple[np.ndarray, str, str]:
    dataset_config = config["dataset"]
    dataset = load_dataset(
        dataset_config["path"],
        dataset_config.get("subset"),
        split=dataset_config["split"],
    )
    audio_column = dataset_config["audio_column"]
    dataset = dataset.cast_column(audio_column, Audio(sampling_rate=16_000))
    row = dataset[int(dataset_config.get("example_index", 0))]
    audio = row[audio_column]
    return (
        np.asarray(audio["array"], dtype=np.float32),
        str(row[dataset_config["text_column"]]).strip(),
        str(row.get("id", dataset_config.get("example_index", 0))),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/audio_llm/qwen2_audio_smoke.yaml"
    )
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    seed = int(config["runtime"].get("seed", 13))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    audio, reference, sample_id = load_example(config)
    model_config = config["model"]
    wrapper = Qwen2AudioWrapper(
        model_config["name"],
        device=config["runtime"].get("device"),
        dtype=model_config.get("dtype", "bfloat16"),
        load_in_4bit=bool(model_config.get("load_in_4bit", True)),
        freeze_audio_encoder=bool(model_config.get("freeze_audio_encoder", True)),
    )

    instruction = config["task"]["instruction"]
    prediction = wrapper.generate(audio, instruction, **config.get("generation", {}))
    contrast_instruction = config["task"].get("contrast_instruction")
    contrast_prediction = (
        wrapper.generate(audio, contrast_instruction, **config.get("generation", {}))
        if contrast_instruction
        else None
    )
    with torch.no_grad():
        target_loss = wrapper.sft_loss(audio, instruction, reference)
        scores = wrapper.sequence_log_probs(
            audio,
            instruction,
            [reference, "This response is not grounded in the supplied audio."],
        )

    print(f"sample_id: {sample_id}")
    print(f"sampling_rate: {wrapper.sampling_rate}")
    print(f"instruction: {instruction}")
    print(f"reference: {reference}")
    print(f"prediction: {prediction}")
    if contrast_instruction:
        print(f"contrast_instruction: {contrast_instruction}")
        print(f"contrast_prediction: {contrast_prediction}")
    print(f"target_sft_loss: {float(target_loss):.6f}")
    print(f"candidate_log_probs: {[float(value) for value in scores]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
