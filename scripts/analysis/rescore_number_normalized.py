"""Rescore stored outputs with (1) number normalisation on both sides and
(2) fillers removed from the reference. Nothing is decoded again.

WER stays the repository's definition: jiwer WER per utterance on text reduced
to [a-z0-9], averaged over utterances.

    verbatim : reference and output as they are (the current number)
    numbers  : thousands separators removed, number words folded to digits
               with the repository's inverse_normalize_number_words, both sides
    fluent   : reference with um / uh / erm / mm / you know removed
               (data_prep.ami_disfluency.strip_fillers); output untouched
    both     : the two together
"""
import sys, io, json, re, os
sys.path.insert(0, ".")
import numpy as np
import jiwer
import pyarrow.parquet as pq
from data_prep.text_preprocessing import inverse_normalize_number_words as inn
from data_prep.ami_disfluency import strip_fillers

RESULTS = os.environ.get("HELDOUT_RESULTS", os.path.expanduser("~/heldout_results"))
OUT = os.path.join(RESULTS, "rescore_nn_fluent.json")
TED = os.environ.get("TEDLIUM_TEST_PARQUET", "/opt/dlami/nvme/tedlium/data/test-00000-of-00001-05350587dc944f81.parquet")
JUNK = re.compile(r"ignore_time_segment_in_scoring", re.I)


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (t or "").lower())).strip()


def numbers(t):
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t or "")
    return inn(t)


def fluent(ref):
    cleaned = strip_fillers(ref)
    out = cleaned.fluent
    return out if norm(out) else ref


for probe in ("two thousand and seven", "nineteen eighty four", "10,000 dollars", "ten thousand dollars", "no one knows", "one of the first two", "the 1st 2", "twenty one percent", "21%"):
    print(f"   {probe!r:26} -> {norm(numbers(probe))!r}")
for probe in ("um i think so yeah you know", "terrible you know", "UH WELL IT'LL BE YOU KNOW STILL"):
    print(f"   {probe!r:36} -> fluent {fluent(probe)!r}")

# ---------------- references ----------------
def rows(f):
    return [json.loads(l) for l in open(f)]

FLEURS = {
    "Base": ("grpo_fix_both_1ep", "base"), "SFT (raw)": ("sft_full_v3", "sft"), "SFT (prep)": ("sft_preprocessed_full_v1", "sft"),
    "SFT+AMI": ("sft_fleurs_ami_v1", "sft"), "SFT (prep, punct.)": ("sft_preprocessed_raw_v1", "sft"),
    "SFT+AMI (punct.)": ("sft_fleurs_ami_raw_v1", "sft"), "DPO v3": ("dpo_full_v3", "dpo"), "DPO v4": ("dpo_full_v4", "dpo"),
    "DPO+AMI": ("dpo_fleurs_ami_v1", "dpo"), "GRPO v3": ("grpo_full_v3", "grpo"), "GRPO v4": ("grpo_full_v4", "grpo"),
    "GRPO+AMI": ("grpo_fleurs_ami_v1", "grpo"), "GRPO fix": ("grpo_fix_both_1ep", "grpo"),
    "GRPO fix (penalty)": ("grpo_fix_reward_1ep", "grpo"), "GRPO fix (weight)": ("grpo_fix_weight_1ep", "grpo"),
    "GRPO control": ("grpo_fix_control_1ep", "grpo"),
}
HELD = {"SFT (prep, punct.)": "SFT prep raw", "SFT+AMI (punct.)": "SFT+AMI raw", "GRPO fix": "GRPO fix both",
        "GRPO fix (penalty)": "GRPO fix reward", "GRPO fix (weight)": "GRPO fix weight"}
ORDER = list(FLEURS)

sets = {}
base_rows = rows("outputs/grpo_fix_both_1ep/base_predictions.jsonl")
fl_refs = [r["reference"] for r in base_rows]
fl = {}
for name, (d, tag) in FLEURS.items():
    R = rows(f"outputs/{d}/{tag}_predictions.jsonl")
    assert len(R) == len(fl_refs) and all(norm(a["reference"]) == norm(b) for a, b in zip(R, fl_refs)), name
    fl[name] = [r["prediction"] for r in R]
sets["FLEURS"] = (fl_refs, fl)

held = {}
for f in ("heldout_preds", "ami_rl_preds", "sft_raw_preds", "grpo_fix_preds"):
    held.update(json.load(open(os.path.join(RESULTS, f"{f}.json"))))

texts = pq.read_table(TED, columns=["text"]).column("text").to_pylist()
ted_refs = []
for t in texts:
    t = str(t).strip()
    if JUNK.search(t) or len(norm(t).split()) < 3:
        continue
    ted_refs.append(t)
    if len(ted_refs) >= 600:
        break
sets["TED-LIUM"] = (ted_refs, {n: held[f"{HELD.get(n, n)}||TED-LIUM"] for n in ORDER})

cache = os.path.join(RESULTS, "ami_test_refs_500.json")
if os.path.exists(cache):
    ami_refs = json.load(open(cache))
else:
    from datasets import load_dataset, Audio
    ds = load_dataset("edinburghcstr/ami", "ihm", split="test", streaming=True).cast_column("audio", Audio(decode=False))
    ami_refs = []
    for row in ds:
        if len(ami_refs) >= 500:
            break
        cl = strip_fillers(str(row["text"]))
        if cl.degenerate or len(norm(cl.verbatim).split()) < 3:
            continue
        if not row["audio"].get("bytes"):
            continue
        ami_refs.append(cl.verbatim)
    json.dump(ami_refs, open(cache, "w"))
sets["AMI IHM"] = (ami_refs, {n: held[f"{HELD.get(n, n)}||AMI IHM"] for n in ORDER})

# ---------------- scoring ----------------
def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    if not r:
        return 0.0
    return float(jiwer.wer(r, h)) if h else 1.0

rng = np.random.default_rng(0)
result = {}
for sname, (refs, preds) in sets.items():
    ref_f = [fluent(r) for r in refs]
    changed = sum(norm(a) != norm(b) for a, b in zip(refs, ref_f))
    ref_n = [numbers(r) for r in refs]
    ref_b = [numbers(r) for r in ref_f]
    print(f"\n### {sname}: {len(refs)} utterances; references changed by filler removal: {changed}; by number normalisation: {sum(norm(a) != norm(b) for a, b in zip(refs, ref_n))}")
    print(f"{'system':<20}{'verbatim':>9}{'numbers':>9}{'fluent':>8}{'both':>8} | {'gap verbatim':>12}{'gap both':>10}{'95% CI (both)':>18}")
    per = {}
    for name in ORDER:
        hyp = preds[name]
        assert len(hyp) == len(refs), (sname, name, len(hyp))
        hyp_n = [numbers(h) for h in hyp]
        per[name] = np.array([[wer(r, h), wer(rn, hn), wer(rf, h), wer(rb, hn)]
                              for r, h, rn, hn, rf, rb in zip(refs, hyp, ref_n, hyp_n, ref_f, ref_b)])
    for name in ORDER:
        m = 100 * per[name].mean(0)
        d0 = per[name][:, 0] - per["Base"][:, 0]; d3 = per[name][:, 3] - per["Base"][:, 3]
        if name == "Base":
            ci = ""
        else:
            bs = [d3[rng.integers(0, len(d3), len(d3))].mean() for _ in range(2000)]
            ci = "[%+.2f, %+.2f]" % (100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5))
        print(f"{name:<20}{m[0]:>9.2f}{m[1]:>9.2f}{m[2]:>8.2f}{m[3]:>8.2f} | {100*d0.mean():>+12.2f}{100*d3.mean():>+10.2f}{ci:>18}")
        d1 = per[name][:, 1] - per["Base"][:, 1]
        bs1 = [d1[rng.integers(0, len(d1), len(d1))].mean() for _ in range(2000)]
        result[f"{name}||{sname}"] = {"verbatim": m[0], "numbers": m[1], "fluent": m[2], "both": m[3],
                                      "gap_verbatim": 100 * d0.mean(), "gap_both": 100 * d3.mean(), "ci_both": ci,
                                      "gap_numbers": 100 * d1.mean(),
                                      "ci_numbers": [100 * float(np.percentile(bs1, 2.5)), 100 * float(np.percentile(bs1, 97.5))]}
json.dump(result, open(OUT, "w"), indent=1)
print("\nwrote", OUT)
