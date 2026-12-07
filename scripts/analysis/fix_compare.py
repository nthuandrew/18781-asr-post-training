"""Compare the one-epoch fix arms with GRPO v4 over the same first epoch (same seed, same order)."""
import sys, json, re, os
import numpy as np
sys.path.insert(0, ".")
from evaluation.metrics import unseen_symbol_rate

WIN, EPOCH = 400, 2602
ARMS = [("v4 (unfixed, 5-epoch run)", "outputs/grpo_full_v4"), ("control", "outputs/grpo_fix_control_1ep"),
        ("reward only", "outputs/grpo_fix_reward_1ep"), ("weighting only", "outputs/grpo_fix_weight_1ep"),
        ("both", "outputs/grpo_fix_both_1ep")]
norm = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
for name, d in ARMS:
    f = f"{d}/training_samples.jsonl"
    if not os.path.exists(f):
        continue
    bins = {}
    for line in open(f):
        r = json.loads(line)
        if r["sample_step"] >= EPOCH:
            break
        b = bins.setdefault(r["sample_step"] // WIN, {"n": 0, "acc": 0, "hyp": 0, "q": 0, "top1q": 0, "sym": 0, "distinct": [], "shift": [], "shiftq": []})
        h = r["hypotheses"]
        b["n"] += 1; b["acc"] += bool(r["accepted"]); b["hyp"] += len(h)
        b["q"] += sum(x.lstrip().startswith('"') for x in h); b["top1q"] += bool(h) and h[0].lstrip().startswith('"')
        b["sym"] += sum(unseen_symbol_rate(r["reference"], x) > 0 for x in h)
        b["distinct"].append(len({norm(x) for x in h}))
        if "old_policy_logps" in r:
            for x, a, c in zip(h, r["old_policy_logps"], r["reference_logps"]):
                (b["shiftq"] if '"' in x else b["shift"]).append(a - c)
    print(f"\n=== {name}  ({d})")
    print(f"{'steps':>11} {'used%':>6} {'top1 quote%':>12} {'quote-led%':>11} {'any unseen sym%':>16} {'distinct/16':>12} {'shift clean':>12} {'shift quoted':>13}")
    for k in sorted(bins):
        b = bins[k]
        s1 = np.mean(b["shift"]) if b["shift"] else float("nan"); s2 = np.mean(b["shiftq"]) if b["shiftq"] else float("nan")
        print(f"{k*WIN:>5}-{min((k+1)*WIN, EPOCH):<5} {100*b['acc']/b['n']:>6.1f} {100*b['top1q']/b['n']:>12.1f} {100*b['q']/b['hyp']:>11.1f} {100*b['sym']/b['hyp']:>16.1f} {np.mean(b['distinct']):>12.1f} {s1:>12.3f} {s2:>13.3f}")
    c = f"{d}/comparison.json"; p = f"{d}/grpo_predictions.jsonl"
    if name.startswith("v4"):
        print("  (test numbers below are after 5 epochs, not 1)")
    if os.path.exists(c) and os.path.exists(p):
        m = json.load(open(c)); preds = [json.loads(l)["prediction"] for l in open(p)]
        g, b0 = m["grpo"], m["base"]
        print(f"  FLEURS test (647, beam 1): WER {100*g['wer']:.2f} (base {100*b0['wer']:.2f})  format {100*g['format_compliance']:.2f}  miss {100*g['harmful_edit_rate']:.2f}  "
              f"ins/del/sub {100*g['insertion_rate']:.2f}/{100*g['deletion_rate']:.2f}/{100*g['substitution_rate']:.2f}  reward {100*g['reference_aware_reward']:.2f} (base {100*b0['reference_aware_reward']:.2f})")
        print(f"  outputs with a quote mark: {sum(chr(34) in x for x in preds)}/{len(preds)}   quote marks per output: {np.mean([x.count(chr(34)) for x in preds]):.2f}   "
              f"commas: {sum(x.count(',') for x in preds)}   capitalised start: {100*np.mean([x.lstrip()[:1].isupper() for x in preds]):.1f}%")
