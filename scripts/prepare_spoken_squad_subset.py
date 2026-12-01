#!/usr/bin/env python3
"""Range-download a small, deterministic Spoken-SQuAD audio subset."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import random
import re
import struct
from math import gcd
from typing import Any, BinaryIO, Sequence
import zipfile

import numpy as np
import requests
from remotezip import RemoteZip
from scipy.signal import resample_poly
import soundfile


ARCHIVE_URL = (
    "https://speech.ee.ntu.edu.tw/~chiahsuan/Spoken-SQuAD/"
    "Spoken-SQuAD_audio.zip"
)
METADATA_URL = {
    "train": "https://raw.githubusercontent.com/Chia-Hsuan-Lee/Spoken-SQuAD/master/spoken_train-v1.1.json",
    "test": "https://raw.githubusercontent.com/Chia-Hsuan-Lee/Spoken-SQuAD/master/spoken_test-v1.1.json",
}
INNER_MEMBER = {
    "train": "Spoken-SQuAD_audio/train_wav.zip",
    "test": "Spoken-SQuAD_audio/dev_wav.zip",
}
INNER_PREFIX = {"train": "train_wav", "test": "dev_wav"}


class HTTPRangeReader(io.RawIOBase):
    """Expose a bounded byte range of a remote object as a seekable file."""

    def __init__(self, url: str, base_offset: int, size: int) -> None:
        self.url = url
        self.base_offset = int(base_offset)
        self.size = int(size)
        self.position = 0
        self.session = requests.Session()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            position = offset
        elif whence == 1:
            position = self.position + offset
        elif whence == 2:
            position = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if position < 0:
            raise ValueError("Cannot seek before the bounded range")
        self.position = min(position, self.size)
        return self.position

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        start = self.base_offset + self.position
        response = self.session.get(
            self.url,
            headers={"Range": f"bytes={start}-{start + size - 1}"},
            timeout=120,
        )
        response.raise_for_status()
        if response.status_code != 206 or len(response.content) != size:
            raise OSError(
                f"Range server returned status={response.status_code}, "
                f"bytes={len(response.content)}, expected={size}"
            )
        self.position += size
        return response.content

    def close(self) -> None:
        self.session.close()
        super().close()


def _download_metadata(split: str, output_dir: Path) -> Path:
    path = output_dir / "metadata" / f"spoken_{split}-v1.1.json"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(METADATA_URL[split], timeout=120)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def _inner_zip_reader(split: str) -> HTTPRangeReader:
    member_name = INNER_MEMBER[split]
    with RemoteZip(ARCHIVE_URL) as outer:
        info = outer.getinfo(member_name)
    response = requests.get(
        ARCHIVE_URL,
        headers={"Range": f"bytes={info.header_offset}-{info.header_offset + 29}"},
        timeout=120,
    )
    response.raise_for_status()
    header = struct.unpack("<IHHHHHIIIHH", response.content)
    if header[0] != 0x04034B50:
        raise zipfile.BadZipFile("Invalid outer local-file header")
    name_length, extra_length = header[-2:]
    data_offset = info.header_offset + 30 + name_length + extra_length
    return HTTPRangeReader(ARCHIVE_URL, data_offset, info.file_size)


def _unique_answers(qa: dict[str, Any]) -> list[str]:
    return list(
        dict.fromkeys(
            str(answer["text"]).strip()
            for answer in qa["answers"]
            if str(answer["text"]).strip()
        )
    )


def prepare_subset(
    *,
    split: str,
    examples: int,
    output_dir: Path,
    max_duration_seconds: float,
    seed: int,
    sampling_rate: int,
) -> Path:
    metadata_path = _download_metadata(split, output_dir)
    articles = json.loads(metadata_path.read_text(encoding="utf-8"))["data"]
    range_reader = _inner_zip_reader(split)
    prefix = INNER_PREFIX[split]
    pattern = re.compile(rf"{prefix}/(\d+)_(\d+)_(\d+)\.wav")
    with zipfile.ZipFile(range_reader) as archive:
        grouped: dict[tuple[int, int], list[zipfile.ZipInfo]] = {}
        for info in archive.infolist():
            match = pattern.fullmatch(info.filename)
            if match:
                grouped.setdefault(
                    (int(match.group(1)), int(match.group(2))), []
                ).append(info)

        candidates: list[tuple[tuple[int, int], list[zipfile.ZipInfo], float]] = []
        for key, infos in grouped.items():
            article_index, paragraph_index = key
            if article_index >= len(articles):
                continue
            paragraphs = articles[article_index]["paragraphs"]
            if paragraph_index >= len(paragraphs):
                continue
            estimated_duration = sum(info.file_size for info in infos) / (
                sampling_rate * 2
            )
            if estimated_duration <= max_duration_seconds:
                candidates.append((key, infos, estimated_duration))
        random.Random(seed).shuffle(candidates)

        selected: list[dict[str, Any]] = []
        selected_contexts: dict[tuple[int, int], list[zipfile.ZipInfo]] = {}
        for (article_index, paragraph_index), infos, estimated_duration in candidates:
            paragraph = articles[article_index]["paragraphs"][paragraph_index]
            qas = list(paragraph["qas"])
            random.Random(f"{seed}:{article_index}:{paragraph_index}").shuffle(qas)
            for qa in qas:
                answers = _unique_answers(qa)
                if not answers:
                    continue
                source_id = f"{split}:{article_index}:{paragraph_index}"
                selected.append(
                    {
                        "id": str(qa["id"]),
                        "source_id": source_id,
                        "audio_path": f"audio/{split}/{article_index}_{paragraph_index}.wav",
                        "question": str(qa["question"]).strip(),
                        "answers": answers,
                        "context": str(paragraph["context"]),
                        "duration_seconds": estimated_duration,
                    }
                )
                selected_contexts[(article_index, paragraph_index)] = infos
                if len(selected) >= examples:
                    break
            if len(selected) >= examples:
                break
        if len(selected) < examples:
            raise RuntimeError(
                f"Only found {len(selected)} eligible examples, requested {examples}"
            )

        answer_pool = [row["answers"][0] for row in selected]
        for index, row in enumerate(selected):
            for offset in range(1, len(answer_pool) + 1):
                negative = answer_pool[(index + offset) % len(answer_pool)]
                if negative.lower() not in {answer.lower() for answer in row["answers"]}:
                    row["hard_negative"] = negative
                    break

        for (article_index, paragraph_index), infos in selected_contexts.items():
            relative_path = Path(
                f"audio/{split}/{article_index}_{paragraph_index}.wav"
            )
            audio_path = output_dir / relative_path
            if audio_path.exists():
                continue
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            segments: list[np.ndarray] = []
            ordered = sorted(
                infos,
                key=lambda info: int(Path(info.filename).stem.rsplit("_", 1)[1]),
            )
            for info in ordered:
                samples, rate = soundfile.read(
                    io.BytesIO(archive.read(info)), dtype="float32"
                )
                if samples.ndim == 2:
                    samples = samples.mean(axis=1)
                if rate != sampling_rate:
                    divisor = gcd(int(rate), int(sampling_rate))
                    samples = resample_poly(
                        samples,
                        sampling_rate // divisor,
                        int(rate) // divisor,
                    )
                segments.append(np.asarray(samples, dtype=np.float32))
            silence = np.zeros(int(0.05 * sampling_rate), dtype=np.float32)
            combined = np.concatenate(
                [part for segment in segments for part in (segment, silence)][:-1]
            )
            soundfile.write(audio_path, combined, sampling_rate, subtype="PCM_16")
            actual_duration = len(combined) / sampling_rate
            for row in selected:
                if row["source_id"] == f"{split}:{article_index}:{paragraph_index}":
                    row["duration_seconds"] = actual_duration

    range_reader.close()
    manifest_path = output_dir / f"manifest_{split}.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--examples", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/spoken_squad"))
    parser.add_argument("--max-duration-seconds", type=float, default=30.0)
    parser.add_argument("--sampling-rate", type=int, default=16_000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args(argv)
    if args.examples <= 1:
        parser.error("--examples must be greater than one to build hard negatives")
    path = prepare_subset(
        split=args.split,
        examples=args.examples,
        output_dir=args.output_dir,
        max_duration_seconds=args.max_duration_seconds,
        seed=args.seed,
        sampling_rate=args.sampling_rate,
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
