"""Build the word-count-matched FLEURS + AMI training set on the NVMe (punctuated FLEURS references).

Identical to build_fleurs_ami_mix.py except that the FLEURS training text comes from
`raw_transcription` (human punctuation and casing) instead of `transcription`.
The AMI word budget is still computed from the `transcription`-based target so
the AMI half is the same utterances as before.

Same selection as the SFT+AMI run (seed 13, AMI IHM train in stream order, half
filler-bearing and half random, stopped at the FLEURS word budget).

Columns
    text      style reference: AMI lowercased -> strip_fillers -> format_sft_v1,
              FLEURS -> format_sft_v1. This is the SFT+AMI target.
    verbatim  same formatting but AMI fillers kept (FLEURS identical to text).
The test split is FLEURS en_us test with RAW transcriptions in both columns.
"""
import sys, os, re, json, random
sys.path.insert(0, ".")
import pyarrow as pa, pyarrow.parquet as pq
from datasets import load_dataset, Audio
from data_prep.ami_disfluency import strip_fillers
from data_prep.text_preprocessing import transform_training_text

OUT = "/opt/dlami/nvme/sft_fleurs_ami_raw"
os.makedirs(OUT, exist_ok=True)
FILLER = re.compile(r"\b(?:um|uh|erm|mm|you\s+know)\b")
SCHEMA = pa.schema([
    ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
    ("text", pa.string()), ("verbatim", pa.string()),
    ("id", pa.string()), ("source", pa.string()),
])


def _norm(t):
    t = re.sub(r"[^a-z0-9]+", " ", (t or "").lower())
    return re.sub(r"\s+", " ", t).strip()


def nwords(t):
    return len(_norm(t).split())


def write(rows, path):
    writer = pq.ParquetWriter(path, SCHEMA)
    for start in range(0, len(rows), 256):
        chunk = rows[start:start + 256]
        audio = pa.StructArray.from_arrays(
            [pa.array([r["bytes"] for r in chunk], type=pa.binary()),
             pa.array([""] * len(chunk), type=pa.string())],
            names=["bytes", "path"])
        writer.write_batch(pa.RecordBatch.from_arrays(
            [audio,
             pa.array([r["text"] for r in chunk], type=pa.string()),
             pa.array([r["verbatim"] for r in chunk], type=pa.string()),
             pa.array([r["id"] for r in chunk], type=pa.string()),
             pa.array([r["source"] for r in chunk], type=pa.string())],
            schema=SCHEMA))
    writer.close()
    return round(os.path.getsize(path) / 1e6, 1)


def audio_bytes(a):
    b = a.get("bytes")
    if b is None and a.get("path"):
        b = open(a["path"], "rb").read()
    return b


# ---------- FLEURS half ----------
print("loading FLEURS train...", flush=True)
fl = load_dataset("google/fleurs", "en_us", split="train").cast_column("audio", Audio(decode=False))
fl_rows = []
fl_words = 0
for r in fl:
    budget_text = transform_training_text(str(r["transcription"]).strip(), "format_sft_v1")
    tgt = transform_training_text(str(r["raw_transcription"]).strip(), "format_sft_v1")
    b = audio_bytes(r["audio"])
    if not budget_text or not tgt or not b:
        continue
    fl_rows.append({"bytes": b, "text": tgt, "verbatim": tgt, "id": f"fleurs/{r['id']}", "source": "fleurs"})
    fl_words += nwords(budget_text)
print(json.dumps({"fleurs_utts": len(fl_rows), "fleurs_words": fl_words}), flush=True)

# ---------- AMI half ----------
TARGET = fl_words
print(f"streaming AMI IHM train until ~{TARGET} words...", flush=True)
ami = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True).cast_column("audio", Audio(decode=False))
random.seed(13)
fill_rows, rand_rows = [], []
fw = rw = seen = 0
for r in ami:
    seen += 1
    raw = str(r["text"]).strip()
    cl = strip_fillers(raw.lower())
    if cl.degenerate:
        continue
    tgt = transform_training_text(cl.fluent, "format_sft_v1")
    w = nwords(tgt)
    if w < 3:
        continue
    has = bool(FILLER.search(_norm(raw)))
    row = None
    if has and fw < TARGET // 2:
        row, bucket = "ami_filler", fill_rows
    elif (not has) and rw < TARGET - TARGET // 2 and random.random() < 0.25:
        row, bucket = "ami_random", rand_rows
    if row:
        b = r["audio"].get("bytes")
        if b:
            bucket.append({"bytes": b, "text": tgt,
                           "verbatim": transform_training_text(cl.verbatim, "format_sft_v1"),
                           "id": f"ami/{r['audio_id']}", "source": row})
            if row == "ami_filler":
                fw += w
            else:
                rw += w
    if fw >= TARGET // 2 and rw >= TARGET - TARGET // 2:
        break
    if seen % 20000 == 0:
        print(f"  scanned {seen}  filler_words={fw}  random_words={rw}", flush=True)
print(json.dumps({"ami_scanned": seen, "ami_filler_utts": len(fill_rows), "ami_random_utts": len(rand_rows),
                  "ami_total_utts": len(fill_rows) + len(rand_rows), "ami_words": fw + rw}), flush=True)

rows = fl_rows + fill_rows + rand_rows
random.shuffle(rows)
mb = write(rows, f"{OUT}/train-00000-of-00001.parquet")
print(json.dumps({"train_rows": len(rows), "MB": mb, "fleurs_words": fl_words, "ami_words": fw + rw}), flush=True)
for r in [x for x in rows if x["source"] == "fleurs"][:3]:
    print("  fleurs  :", r["text"][:110])
for r in [x for x in rows if x["source"] == "ami_filler"][:3]:
    print("  verbatim:", r["verbatim"][:80])
    print("  text    :", r["text"][:80])
del rows, fl_rows, fill_rows, rand_rows

# ---------- test split: FLEURS test, RAW references ----------
te = load_dataset("google/fleurs", "en_us", split="test").cast_column("audio", Audio(decode=False))
te_rows = []
for r in te:
    b = audio_bytes(r["audio"])
    if not b:
        continue
    t = str(r["transcription"]).strip()
    te_rows.append({"bytes": b, "text": t, "verbatim": t, "id": f"fleurs/{r['id']}", "source": "fleurs"})
mb = write(te_rows, f"{OUT}/test-00000-of-00001.parquet")
print(json.dumps({"test_rows": len(te_rows), "MB": mb}), flush=True)
print("MIX BUILD DONE", flush=True)
