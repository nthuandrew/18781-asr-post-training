"""Evaluate checkpoints on the two held-out test sets: AMI IHM and TED-LIUM.

FLEURS is in-domain and is scored by each training run itself. These two sets
are scored here, with beam size 1:

    AMI IHM   edinburghcstr/ami, config ihm, split test, in streaming order:
              the first N utterances that are not filler-only and have at
              least 3 words. The reference is the verbatim transcript.
    TED-LIUM  sanchit-gandhi/tedlium-data, test parquet, in file order: the
              first N rows that are not "ignore_time_segment_in_scoring" and
              have at least 3 words.

Neither subset is a random sample.

Usage (from the repository root):

    python scripts/heldout_eval.py --out-prefix results/heldout \\
        --system "Base=" \\
        --system "GRPO fix=outputs/grpo_fix_both_1ep/grpo.pt"

An empty checkpoint means the pretrained model. Writes
<out-prefix>_preds.json   {"<label>||<set>": [output, ...]}
<out-prefix>_metrics.json {"<label>||<set>": {...}}
<out-prefix>_refs.json    {"<set>": [reference, ...]}

WER is the repository's wer_score averaged over utterances. The
number-normalised WER removes thousands separators and folds number words to
digits on both sides before scoring.
"""
import argparse
import io
import json
import os
import re
import sys

sys.path.insert(0, ".")
import numpy as np
import pyarrow.parquet as pq
import soundfile
import torch
from datasets import Audio, load_dataset

from data_prep.ami_disfluency import strip_fillers
from data_prep.text_preprocessing import inverse_normalize_number_words
from evaluation.metrics import format_compliance, harmful_edit_rate, wer_score
from experiments.asr_common import ModelConfig, OWSMModel, RuntimeConfig

FILLER = re.compile(r"\b(?:um|uh|erm|mm|you\s+know)\b")
JUNK = re.compile(r"ignore_time_segment_in_scoring", re.I)
DEFAULT_TED = "/opt/dlami/nvme/tedlium/data/test-00000-of-00001-05350587dc944f81.parquet"


def _norm(text):
    text = re.sub(r"[^a-z0-9]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", text).strip()


def _numbers(text):
    return inverse_normalize_number_words(re.sub(r"(?<=\d),(?=\d{3}\b)", "", text or ""))


def _decode(audio_bytes):
    speech, rate = soundfile.read(io.BytesIO(audio_bytes), dtype="float32")
    if rate != 16000:
        return None
    return speech.mean(axis=1) if speech.ndim == 2 else speech


def load_ami(limit):
    stream = load_dataset("edinburghcstr/ami", "ihm", split="test", streaming=True).cast_column(
        "audio", Audio(decode=False)
    )
    out = []
    for row in stream:
        if len(out) >= limit:
            break
        cleaned = strip_fillers(str(row["text"]))
        if cleaned.degenerate or len(_norm(cleaned.verbatim).split()) < 3:
            continue
        audio_bytes = row["audio"].get("bytes")
        speech = _decode(audio_bytes) if audio_bytes else None
        if speech is None:
            continue
        out.append({"speech": speech, "ref": cleaned.verbatim})
    return out


def load_ted(limit, parquet_path):
    table = pq.read_table(parquet_path)
    out = []
    for text, audio in zip(table.column("text").to_pylist(), table.column("audio").to_pylist()):
        if len(out) >= limit:
            break
        text = str(text).strip()
        if JUNK.search(text) or len(_norm(text).split()) < 3:
            continue
        audio_bytes = audio.get("bytes") if isinstance(audio, dict) else None
        speech = _decode(audio_bytes) if audio_bytes else None
        if speech is None:
            continue
        out.append({"speech": speech, "ref": text})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", action="append", required=True, metavar="LABEL=CHECKPOINT",
                        help="system to score; leave the checkpoint empty for the pretrained model")
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--ted-parquet", default=os.environ.get("TEDLIUM_TEST_PARQUET", DEFAULT_TED))
    parser.add_argument("--n-ami", type=int, default=500)
    parser.add_argument("--n-ted", type=int, default=600)
    args = parser.parse_args()

    systems = []
    for item in args.system:
        label, _, checkpoint = item.partition("=")
        if checkpoint and not os.path.exists(checkpoint):
            parser.error(f"checkpoint not found: {checkpoint}")
        systems.append((label.strip(), checkpoint.strip() or None))

    print("loading held-out sets...", flush=True)
    sets = {"AMI IHM": load_ami(args.n_ami), "TED-LIUM": load_ted(args.n_ted, args.ted_parquet)}
    for name, samples in sets.items():
        print(f"  {name}: {len(samples)} utterances", flush=True)
    out_dir = os.path.dirname(args.out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(f"{args.out_prefix}_refs.json", "w") as handle:
        json.dump({name: [s["ref"] for s in samples] for name, samples in sets.items()}, handle)

    predictions = {}
    for label, checkpoint in systems:
        runner = OWSMModel(ModelConfig(), RuntimeConfig(device="cuda" if torch.cuda.is_available() else "cpu"))
        if checkpoint:
            payload = torch.load(checkpoint, map_location=runner.device, weights_only=False)
            runner.model.load_state_dict(payload["state_dict"])
        for name, samples in sets.items():
            outputs = []
            for index, sample in enumerate(samples):
                hypotheses = runner.generate(sample["speech"])
                outputs.append(hypotheses[0] if hypotheses else "")
                if (index + 1) % 200 == 0:
                    print(f"  {label} / {name}: {index + 1}/{len(samples)}", flush=True)
            predictions[f"{label}||{name}"] = outputs
            with open(f"{args.out_prefix}_preds.json", "w") as handle:
                json.dump(predictions, handle)
        del runner
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metrics = {}
    for name, samples in sets.items():
        refs = [s["ref"] for s in samples]
        print(f"\n### {name}  (n={len(samples)})")
        header = f"{'System':<24}{'WER':>9}{'NumNormWER':>12}{'Format':>9}{'Miss':>9}{'Filler%':>9}"
        print(header)
        print("-" * len(header))
        for label, _ in systems:
            outputs = predictions[f"{label}||{name}"]
            row = {
                "wer": float(np.mean([wer_score(r, h) for r, h in zip(refs, outputs)])),
                "nnwer": float(np.mean([wer_score(_numbers(r), _numbers(h)) for r, h in zip(refs, outputs)])),
                "format": float(np.mean([format_compliance(h) for h in outputs])),
                "miss": float(np.mean([harmful_edit_rate(r, h) for r, h in zip(refs, outputs)])),
                "hyp_filler_pct": float(100 * np.mean([bool(FILLER.search(_norm(h))) for h in outputs])),
            }
            metrics[f"{label}||{name}"] = row
            print(f"{label:<24}{100 * row['wer']:>8.2f}%{100 * row['nnwer']:>11.2f}%{100 * row['format']:>8.2f}%"
                  f"{100 * row['miss']:>8.2f}%{row['hyp_filler_pct']:>8.1f}%")
    with open(f"{args.out_prefix}_metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=2)


if __name__ == "__main__":
    main()
