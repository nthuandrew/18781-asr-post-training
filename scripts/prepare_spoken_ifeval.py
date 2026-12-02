#!/usr/bin/env python3
"""Prepare disjoint Spoken-IFEval train and VoiceBench evaluation manifests."""

from __future__ import annotations

import argparse
import io
import json
from math import gcd
from pathlib import Path
import random
import subprocess
from typing import Any, Iterable, Sequence

from datasets import Audio, load_dataset
import numpy as np
from scipy.signal import resample_poly
import soundfile


VOICEBENCH_CONSTRAINTS = {
    "change_case:capital_word_frequency",
    "change_case:english_capital",
    "change_case:english_lowercase",
    "combination:repeat_prompt",
    "combination:two_responses",
    "detectable_content:number_placeholders",
    "detectable_content:postscript",
    "detectable_format:constrained_response",
    "detectable_format:json_format",
    "detectable_format:multiple_sections",
    "detectable_format:number_bullet_lists",
    "detectable_format:number_highlighted_sections",
    "detectable_format:title",
    "keywords:existence",
    "keywords:forbidden_words",
    "keywords:frequency",
    "keywords:letter_frequency",
    "length_constraints:nth_paragraph_first_word",
    "length_constraints:number_paragraphs",
    "length_constraints:number_sentences",
    "length_constraints:number_words",
    "punctuation:no_comma",
    "startend:end_checker",
    "startend:quotation",
}
ESPEAK_VOICES = ("en-us", "en-gb", "en-sc", "en-us+f3", "en-gb+m2")


def _parse_kwargs(value: Any) -> list[dict[str, Any]]:
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, list) or not all(isinstance(item, dict) for item in parsed):
        raise ValueError("IFEval kwargs must be a JSON list of objects")
    return parsed


def _select_with_coverage(
    rows: Iterable[dict[str, Any]], *, examples: int, seed: int
) -> list[dict[str, Any]]:
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    selected: list[dict[str, Any]] = []
    covered: set[str] = set()
    remaining = rows[:]
    while remaining and len(selected) < examples:
        best_index = max(
            range(len(remaining)),
            key=lambda index: len(
                set(remaining[index]["instruction_id_list"]) - covered
            ),
        )
        row = remaining.pop(best_index)
        selected.append(row)
        covered.update(row["instruction_id_list"])
    if len(selected) < examples:
        raise RuntimeError(f"Only selected {len(selected)} of {examples} requested rows")
    return selected


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if source_rate == target_rate:
        return samples
    divisor = gcd(int(source_rate), int(target_rate))
    return np.asarray(
        resample_poly(samples, target_rate // divisor, source_rate // divisor),
        dtype=np.float32,
    )


def _synthesize(
    prompt: str, path: Path, *, voice: str, speed: int, sampling_rate: int
) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".source.wav")
    subprocess.run(
        [
            "espeak-ng",
            "-v",
            voice,
            "-s",
            str(speed),
            "-w",
            str(temporary),
            prompt,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    samples, source_rate = soundfile.read(temporary, dtype="float32")
    temporary.unlink()
    samples = _resample(samples, int(source_rate), sampling_rate)
    soundfile.write(path, samples, sampling_rate, subtype="PCM_16")
    return len(samples) / sampling_rate


def _decode_hf_audio(audio: dict[str, Any], sampling_rate: int) -> tuple[np.ndarray, float]:
    if audio.get("bytes") is not None:
        samples, source_rate = soundfile.read(io.BytesIO(audio["bytes"]), dtype="float32")
    elif audio.get("path"):
        samples, source_rate = soundfile.read(audio["path"], dtype="float32")
    else:
        raise ValueError("VoiceBench audio has neither bytes nor path")
    samples = _resample(samples, int(source_rate), sampling_rate)
    return samples, len(samples) / sampling_rate


def _train_candidates(max_prompt_words: int, max_response_words: int) -> list[dict[str, Any]]:
    dataset = load_dataset("argilla/ifeval-like-data", "filtered", split="train")
    rows: list[dict[str, Any]] = []
    for row in dataset:
        ids = [str(value) for value in row["instruction_id_list"]]
        if not ids or not set(ids).issubset(VOICEBENCH_CONSTRAINTS):
            continue
        prompt = str(row["prompt"]).strip()
        response = str(row["response"]).strip()
        if not prompt or not response:
            continue
        if len(prompt.split()) > max_prompt_words or len(response.split()) > max_response_words:
            continue
        kwargs = _parse_kwargs(row["kwargs"])
        if len(ids) != len(kwargs):
            continue
        rows.append(
            {
                "id": f"train-{row['key']}",
                "source_id": f"argilla-{row['key']}",
                "prompt": prompt,
                "response": response,
                "instruction_id_list": ids,
                "kwargs": kwargs,
            }
        )
    return rows


def _fits_generation_budget(
    instruction_ids: Sequence[str],
    kwargs: Sequence[dict[str, Any]],
    *,
    max_response_words: int,
) -> bool:
    """Reject only constraints that require more output than smoke can emit."""
    for instruction_id, values in zip(instruction_ids, kwargs):
        if (
            instruction_id == "length_constraints:number_words"
            and values.get("relation") == "at least"
            and int(values.get("num_words") or 0) > max_response_words
        ):
            return False
    return True


def prepare(
    *,
    output_dir: Path,
    train_examples: int,
    eval_examples: int,
    seed: int,
    sampling_rate: int,
    max_prompt_words: int,
    max_response_words: int,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = _select_with_coverage(
        _train_candidates(max_prompt_words, max_response_words),
        examples=train_examples,
        seed=seed,
    )
    for index, row in enumerate(train_rows):
        relative = Path("audio/train") / f"{row['id']}.wav"
        audio_path = output_dir / relative
        voice = ESPEAK_VOICES[index % len(ESPEAK_VOICES)]
        speed = 155 + 10 * (index % 4)
        duration = _synthesize(
            row["prompt"],
            audio_path,
            voice=voice,
            speed=speed,
            sampling_rate=sampling_rate,
        )
        row.update(
            {
                "audio_path": str(relative),
                "duration_seconds": duration,
                "voice": voice,
                "tts_speed": speed,
            }
        )

    voicebench = load_dataset(
        "hlt-lab/voicebench", "ifeval", split="test"
    ).cast_column("audio", Audio(decode=False))
    eval_candidates = []
    for row in voicebench:
        prompt = str(row["prompt"]).strip()
        ids = [str(value) for value in row["instruction_id_list"]]
        if len(prompt.split()) > max_prompt_words or not ids:
            continue
        kwargs = [dict(value) for value in row["kwargs"]]
        if not _fits_generation_budget(
            ids, kwargs, max_response_words=max_response_words
        ):
            continue
        eval_candidates.append(
            {
                "id": f"voicebench-{row['key']}",
                "source_id": f"voicebench-{row['key']}",
                "prompt": prompt,
                "response": "No reference response is provided.",
                "instruction_id_list": ids,
                "kwargs": kwargs,
                "_audio": row["audio"],
            }
        )
    eval_rows = _select_with_coverage(
        eval_candidates, examples=eval_examples, seed=seed + 1
    )
    for row in eval_rows:
        relative = Path("audio/eval") / f"{row['id']}.wav"
        audio_path = output_dir / relative
        audio_path.parent.mkdir(parents=True, exist_ok=True)
        samples, duration = _decode_hf_audio(row.pop("_audio"), sampling_rate)
        soundfile.write(audio_path, samples, sampling_rate, subtype="PCM_16")
        row["audio_path"] = str(relative)
        row["duration_seconds"] = duration

    train_path = output_dir / "manifest_train.jsonl"
    eval_path = output_dir / "manifest_eval.jsonl"
    for path, rows in ((train_path, train_rows), (eval_path, eval_rows)):
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return train_path, eval_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/spoken_ifeval"))
    parser.add_argument("--train-examples", type=int, default=64)
    parser.add_argument("--eval-examples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--sampling-rate", type=int, default=16_000)
    parser.add_argument("--max-prompt-words", type=int, default=100)
    parser.add_argument("--max-response-words", type=int, default=160)
    args = parser.parse_args(argv)
    if args.train_examples <= 0 or args.eval_examples <= 0:
        parser.error("example counts must be positive")
    train_path, eval_path = prepare(
        output_dir=args.output_dir,
        train_examples=args.train_examples,
        eval_examples=args.eval_examples,
        seed=args.seed,
        sampling_rate=args.sampling_rate,
        max_prompt_words=args.max_prompt_words,
        max_response_words=args.max_response_words,
    )
    print(train_path)
    print(eval_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
