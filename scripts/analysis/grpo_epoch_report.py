"""Per-epoch report of a multi-epoch GRPO run trained with checkpoint_every_epoch.

WER (verbatim and number-normalised) on the three test sets for every epoch, the gap of the last
epoch to Base and to epoch 1 with paired bootstrap intervals, output checks, and the training series.

Usage (from the repository root):
    python scripts/analysis/grpo_epoch_report.py RUN_DIR_NAME "Label" ONE_EPOCH_RUN_DIR_NAME
Needs outputs/RUN_DIR_NAME, the held-out predictions of every epoch written by
scripts/heldout_eval.py ($HELDOUT_RESULTS/RUN_DIR_NAME_preds.json), the Base held-out predictions
($HELDOUT_RESULTS/heldout_preds.json) and the cached reference lists.
"""
import sys, json, re, os
sys.path.insert(0, ".")
import numpy as np, jiwer
from data_prep.text_preprocessing import inverse_normalize_number_words as inn
RUN, LABEL, ONE_EP = sys.argv[1], sys.argv[2], sys.argv[3]
H = os.environ.get("HELDOUT_RESULTS", os.path.expanduser("~/heldout_results")) + "/"
D = f"outputs/{RUN}"
def rows(f): return [json.loads(l) for l in open(f)]
def norm(t): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (t or "").lower())).strip()
def numbers(t): return inn(re.sub(r"(?<=\d),(?=\d{3}\b)", "", t or ""))
def wer(r, h):
    r, h = norm(r), norm(h)
    return float(jiwer.wer(r, h)) if (r and h) else (1.0 if r else 0.0)
def both(refs, hyps):
    v = np.array([wer(r, h) for r, h in zip(refs, hyps)]); n = np.array([wer(numbers(r), numbers(h)) for r, h in zip(refs, hyps)])
    return v, n
def ci(a, b, seed=0, B=2000):
    rng = np.random.default_rng(seed); d = a - b; idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(axis=1) * 100
    return float(d.mean() * 100), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
FILL = re.compile(r"\b(?:um|uh|erm|mm|you\s+know)\b")
QUOTE = re.compile(r"[\"“”]")

fl_base = rows(f"{D}/base_predictions.jsonl"); refs_fl = [r["reference"] for r in fl_base]
FL = {"Base": [r["prediction"] for r in fl_base]}
for e in range(1, 6):
    p = f"{D}/epoch_{e}_predictions.jsonl"
    if os.path.exists(p):
        rr = rows(p); assert [r["reference"] for r in rr] == refs_fl; FL[f"e{e}"] = [r["prediction"] for r in rr]
rr = rows(f"{D}/grpo_predictions.jsonl"); assert [r["reference"] for r in rr] == refs_fl; FL["final"] = [r["prediction"] for r in rr]
one = rows(f"outputs/{ONE_EP}/grpo_predictions.jsonl"); assert [r["reference"] for r in one] == refs_fl; FL["1-epoch run"] = [r["prediction"] for r in one]
print("final predictions identical to epoch 5 predictions:", FL.get("e5") == FL["final"])

hp = json.load(open(H + f"{RUN}_preds.json"))
base_h = json.load(open(H + "heldout_preds.json"))
ami_refs = json.load(open(H + "ami_test_refs_500.json")); ted_refs = json.load(open(H + "ted_test_refs_600.json"))
if isinstance(ami_refs, dict): ami_refs = ami_refs["refs"]
if isinstance(ted_refs, dict): ted_refs = ted_refs["refs"]
ami_refs = [r["ref"] if isinstance(r, dict) else r for r in ami_refs]; ted_refs = [r["ref"] if isinstance(r, dict) else r for r in ted_refs]
print("held-out keys:", list(hp)[:3], "| base keys:", [k for k in base_h if k.startswith("Base")])
SETS = {"FLEURS": (refs_fl, FL), "AMI IHM": (ami_refs, {"Base": base_h["Base||AMI IHM"]}), "TED-LIUM": (ted_refs, {"Base": base_h["Base||TED-LIUM"]})}
for k, v in hp.items():
    lab, sname = k.split("||"); SETS[sname][1][lab.split()[-1]] = v
# held-out outputs of the matching 1-epoch run, for comparison
ONE_EP_HELD = {"grpo_fix_both_1ep": ("grpo_fix_preds.json", "GRPO fix both"),
               "grpo_fleurs_ami_fix_1ep": ("grpo_ami_fix_preds.json", "GRPO+AMI fix")}
if ONE_EP in ONE_EP_HELD and os.path.exists(H + ONE_EP_HELD[ONE_EP][0]):
    f, lab = ONE_EP_HELD[ONE_EP]
    o = json.load(open(H + f))
    for sname in ("AMI IHM", "TED-LIUM"):
        if f"{lab}||{sname}" in o:
            SETS[sname][1]["1-epoch run"] = o[f"{lab}||{sname}"]

print(f"\n### {LABEL}: WER %, verbatim / number-normalised\n")
order = ["Base", "1-epoch run", "e1", "e2", "e3", "e4", "e5", "final"]
print("| System | FLEURS | AMI IHM | TED-LIUM |"); print("|---|---|---|---|")
W = {}
for name in order:
    cells = []
    for sname, (refs, hyps) in SETS.items():
        if name not in hyps: cells.append("n/a"); continue
        assert len(hyps[name]) == len(refs), (sname, name, len(hyps[name]), len(refs))
        v, n = both(refs, hyps[name]); W[(name, sname)] = (v, n)
        cells.append(f"{100*v.mean():.2f} / {100*n.mean():.2f}")
    print(f"| {name} | " + " | ".join(cells) + " |")
print("\nGap of the last epoch to Base, points, with paired bootstrap 95% interval (2,000 resamples):")
for sname in SETS:
    for j, kind in enumerate(("verbatim", "number-normalised")):
        d, lo, hi = ci(W[("final", sname)][j], W[("Base", sname)][j])
        print(f"- {sname}, {kind}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
print("\nGap of epoch 5 to epoch 1 of the same run (paired):")
for sname in SETS:
    if ("e1", sname) in W:
        for j, kind in enumerate(("verbatim", "number-normalised")):
            d, lo, hi = ci(W[("final", sname)][j], W[("e1", sname)][j])
            print(f"- {sname}, {kind}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")

print("\n### Output checks per epoch\n")
print("| System | FLEURS outputs with a quote (of 647) | FLEURS commas | FLEURS capitalised start | FLEURS outputs with a digit | AMI outputs with a filler | AMI outputs over 3x reference length | TED-LIUM outputs over 3x reference length |"); print("|---|---|---|---|---|---|---|---|")
def longs(refs, hyps): return sum(len(norm(h).split()) > 3 * max(len(norm(r).split()), 1) + 5 for r, h in zip(refs, hyps))
for name in order:
    f = FL.get(name)
    if f is None: continue
    a = SETS["AMI IHM"][1].get(name); t = SETS["TED-LIUM"][1].get(name)
    print(f"| {name} | {sum(bool(QUOTE.search(h)) for h in f)} | {sum(h.count(',') for h in f)} | {100*np.mean([h.strip()[:1].isupper() for h in f]):.1f}% | {sum(bool(re.search(r'[0-9]', h)) for h in f)} | "
          + (f"{100*np.mean([bool(FILL.search(norm(h))) for h in a]):.1f}% | {longs(ami_refs, a)}" if a else "n/a | n/a") + " | " + (f"{longs(ted_refs, t)}" if t else "n/a") + " |")

S = rows(f"{D}/training_samples.jsonl"); L = rows(f"{D}/training_log.jsonl")
upd = [r for r in L if "skipped_batch" not in r]
n_ep = max(r.get("epoch", 1) for r in S)
print(f"\n### Training series per epoch ({len(S)} logged utterances, {sum('skipped_batch' in r for r in L)} out-of-memory batches skipped)\n")
print("| Epoch | Utterances | Groups used | Reward of the rank-1 candidate | Mean reward of the 16 | Candidates starting with a quote | Candidates with any symbol outside the reward's alphabet | Distinct word sequences per group | KL to base (last inner pass) |"); print("|---|---|---|---|---|---|---|---|---|")
SYM = re.compile(r"[^A-Za-z0-9\s,;:.!?'’-]")
for e in range(1, n_ep + 1):
    seg = [r for r in S if r.get("epoch") == e]; g = [r for r in seg if r.get("rewards")]
    hyp = [h for r in g for h in r["hypotheses"]]
    kl = [r["kl"] for r in upd if r.get("epoch") == e and r.get("optimization_epoch") == 3 and "kl" in r]
    print(f"| {e} | {len(seg)} | {100*np.mean([bool(r.get('accepted')) for r in seg]):.1f}% | {np.mean([r['rewards'][0] for r in g]):.3f} | {np.mean([np.mean(r['rewards']) for r in g]):.3f} | "
          f"{100*np.mean([h.lstrip().startswith(chr(34)) for h in hyp]):.2f}% | {100*np.mean([bool(SYM.search(h)) for h in hyp]):.2f}% | {np.mean([len({norm(h) for h in r['hypotheses']}) for r in g]):.1f} | {np.mean(kl) if kl else float('nan'):.4f} |")
print("\nskip reasons:", {k: sum(r.get("skip_reason") == k for r in S) for k in {r.get("skip_reason") for r in S if r.get("skip_reason")}})
