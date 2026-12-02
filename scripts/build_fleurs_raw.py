"""FLEURS en_us with punctuated training references, in the original row order.

train: text = format_sft_v1(raw_transcription)   (human punctuation and casing kept)
test : text = transcription                        (unchanged evaluation references)
"""
import sys, os, json
sys.path.insert(0, ".")
import pyarrow as pa, pyarrow.parquet as pq
from datasets import load_dataset, Audio
from data_prep.text_preprocessing import transform_training_text

OUT = "/opt/dlami/nvme/fleurs_raw"
os.makedirs(OUT, exist_ok=True)
SCHEMA = pa.schema([
    ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
    ("text", pa.string()), ("id", pa.string()),
])

def audio_bytes(a):
    b = a.get("bytes")
    if b is None and a.get("path"):
        b = open(a["path"], "rb").read()
    return b

def write(rows, path):
    writer = pq.ParquetWriter(path, SCHEMA)
    for start in range(0, len(rows), 256):
        chunk = rows[start:start + 256]
        audio = pa.StructArray.from_arrays(
            [pa.array([r["bytes"] for r in chunk], type=pa.binary()), pa.array([""] * len(chunk), type=pa.string())],
            names=["bytes", "path"])
        writer.write_batch(pa.RecordBatch.from_arrays(
            [audio, pa.array([r["text"] for r in chunk], type=pa.string()), pa.array([r["id"] for r in chunk], type=pa.string())],
            schema=SCHEMA))
    writer.close()
    return round(os.path.getsize(path) / 1e6, 1)

for split, column, transform in (("train", "raw_transcription", "format_sft_v1"), ("test", "transcription", "none")):
    ds = load_dataset("google/fleurs", "en_us", split=split).cast_column("audio", Audio(decode=False))
    rows = []
    for r in ds:
        text = str(r[column]).strip()
        if transform != "none":
            text = transform_training_text(text, transform)
        b = audio_bytes(r["audio"])
        if not text or not b:
            print("  skipped row", r["id"]); continue
        rows.append({"bytes": b, "text": text, "id": str(r["id"])})
    mb = write(rows, f"{OUT}/{split}-00000-of-00001.parquet")
    print(json.dumps({"split": split, "rows": len(rows), "source_rows": len(ds), "MB": mb, "example": rows[0]["text"][:90]}), flush=True)
print("FLEURS RAW BUILD DONE")
