"""Text-only rebuild of the AMI half of the FLEURS + AMI training set.

Same code path and selection as scripts/build_fleurs_ami_mix_raw.py (seed 13, stream order,
half filler-bearing / half random, FLEURS word budget 55811), without audio.
Counts are compared with the build log to confirm the same rows were selected.
"""
import sys, os, re, json, random, collections
sys.path.insert(0, ".")
from datasets import load_dataset
from data_prep.ami_disfluency import strip_fillers
from data_prep.text_preprocessing import transform_training_text, inverse_normalize_number_words

FILLER = re.compile(r"\b(?:um|uh|erm|mm|you\s+know)\b")
NUMWORD = re.compile(r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b")
def _norm(t):
    t = re.sub(r"[^a-z0-9]+", " ", (t or "").lower())
    return re.sub(r"\s+", " ", t).strip()
def nwords(t):
    return len(_norm(t).split())

TARGET = 55811
try:
    ami = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True).select_columns(["text", "audio_id"])
except Exception as e:
    print("select_columns failed:", e, flush=True)
    from datasets import Audio
    ami = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True).cast_column("audio", Audio(decode=False))
random.seed(13)
rows = []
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
    kind = None
    if has and fw < TARGET // 2:
        kind = "ami_filler"
    elif (not has) and rw < TARGET - TARGET // 2 and random.random() < 0.25:
        kind = "ami_random"
    if kind:
        rows.append({"id": r["audio_id"], "source": kind, "raw": raw, "fluent": cl.fluent, "text": tgt})
        if kind == "ami_filler":
            fw += w
        else:
            rw += w
    if fw >= TARGET // 2 and rw >= TARGET - TARGET // 2:
        break
c = collections.Counter(r["source"] for r in rows)
print(json.dumps({"ami_scanned": seen, "ami_filler_utts": c["ami_filler"], "ami_random_utts": c["ami_random"],
                  "ami_total_utts": len(rows), "ami_words": fw + rw}))
print("expected from build log: scanned 21122, filler 1767, random 2423, total 4190, words 55818")
RESULTS = os.environ.get("HELDOUT_RESULTS", os.path.expanduser("~/heldout_results"))
json.dump(rows, open(os.path.join(RESULTS, "ami_train_targets_text_only.json"), "w"))

n = len(rows)
T = [r["text"] for r in rows]; RAW = [r["raw"] for r in rows]
dig = [r for r in rows if re.search(r"\d", r["text"])]
rawdig = sum(bool(re.search(r"\d", x)) for x in RAW)
numsrc = [r for r in rows if NUMWORD.search(r["raw"].lower())]
changed = [r for r in rows if inverse_normalize_number_words(r["fluent"]) != r["fluent"]]
print(f"\nAMI targets: {n}")
print(f"source transcripts containing a digit: {rawdig}")
print(f"targets containing a digit: {len(dig)} ({100*len(dig)/n:.1f}%)   digit tokens in targets: {sum(len(re.findall(r'[0-9]+', t)) for t in T)}")
print(f"source transcripts with a number word (cardinal/ordinal list): {len(numsrc)}; of those, target has a digit: {sum(bool(re.search(r'[0-9]', r['text'])) for r in numsrc)}")
print(f"targets where inverse_normalize_number_words changed the filler-free text: {len(changed)}")
print(f"raw source: uppercase start {sum(x[:1].isupper() for x in RAW)}, any uppercase letter {sum(bool(re.search('[A-Z]', x)) for x in RAW)}, all-uppercase {sum(x.isupper() for x in RAW)}")
print(f"raw source punctuation counts: " + json.dumps({p: sum(x.count(p) for x in RAW) for p in ",.?!;:'-"}))
print(f"target: any uppercase letter {sum(bool(re.search('[A-Z]', t)) for t in T)}; ends with period {sum(t.endswith('.') for t in T)}; ends with ?/! {sum(t[-1:] in '?!' for t in T)}")
print(f"target punctuation counts: " + json.dumps({p: sum(t.count(p) for t in T) for p in ",.?!;:'-"}))
print(f"targets with a period not at the end: {sum('.' in t[:-1] for t in T)}")
print(f"targets still containing um/uh/erm/mm/you know: {sum(bool(FILLER.search(_norm(t))) for t in T)}  (you know only: {sum(bool(re.search(r'you know', t)) for t in T)})")
print(f"sources containing um/uh/erm/mm/you know: {sum(bool(FILLER.search(_norm(x))) for x in RAW)}")
# which digits appear
tok = collections.Counter(m for t in T for m in re.findall(r"\b[0-9][0-9a-z,.]*\b", t))
print("most common digit tokens:", tok.most_common(15))
one = sum(len(re.findall(r"\bone\b", x.lower())) for x in RAW); one_t = sum(len(re.findall(r"\bone\b", t)) for t in T)
print(f"word 'one' in sources: {one}; left as 'one' in targets: {one_t}; token '1' in targets: {tok.get('1', 0)}")
print("\n--- examples: source has a number word, target has a digit (first 14 in stored order) ---")
for r in dig[:14]:
    print(f"[{r['id']}] ({r['source']})\n   source: {r['raw']}\n   target: {r['text']}")
print("\n--- examples with a multi-digit number ---")
k = 0
for r in dig:
    if re.search(r"[0-9]{2,}", r["text"]) and k < 8:
        k += 1
        print(f"[{r['id']}] ({r['source']})\n   source: {r['raw']}\n   target: {r['text']}")
print("\n--- examples: number word in source, no digit in target ---")
k = 0
for r in numsrc:
    if not re.search(r"[0-9]", r["text"]) and k < 6:
        k += 1
        print(f"[{r['id']}]\n   source: {r['raw']}\n   target: {r['text']}")
