"""Outputs that write the word "to" as the digit "2" (FLEURS en_us test, beam 1).

Word-level alignment (jiwer) of the raw reference and the output, both reduced
to [a-z0-9]. Counted: substitutions whose reference word is "to" and whose
output word is "2". Shown beside it: reference "too" -> "2", reference
"two" -> "2" (a correct number rendering), and "for" -> "4".
"""
import json, re, os
import jiwer

def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (t or "").lower())).strip()

RUNS = [
    ("Base", "sft_preprocessed_full_v1", "base"),
    ("SFT (raw) sft_full_v3", "sft_full_v3", "sft"),
    ("SFT (prep) sft_preprocessed_full_v1", "sft_preprocessed_full_v1", "sft"),
    ("DPO dpo_full_v3", "dpo_full_v3", "dpo"),
    ("GRPO grpo_full_v3", "grpo_full_v3", "grpo"),
    ("DPO dpo_full_v4", "dpo_full_v4", "dpo"),
    ("GRPO fix grpo_fix_both_1ep", "grpo_fix_both_1ep", "grpo"),
    ("SFT+AMI sft_fleurs_ami_raw_v1", "sft_fleurs_ami_raw_v1", "sft"),
    ("DPO+AMI dpo_fleurs_ami_v1", "dpo_fleurs_ami_v1", "dpo"),
    ("GRPO+AMI fix grpo_fleurs_ami_fix_1ep", "grpo_fleurs_ami_fix_1ep", "grpo"),
]
base_refs = None
for label, d, key in RUNS:
    p = f"outputs/{d}/{key}_predictions.jsonl"
    if not os.path.exists(p):
        print(f"{label}: not available ({p} missing)"); continue
    rows = [json.loads(l) for l in open(p)]
    refs = [r["reference"] for r in rows]
    if base_refs is None:
        base_refs = refs
    same = refs == base_refs
    pairs = {"to->2": [], "too->2": [], "two->2": [], "for->4": []}
    any2 = 0
    for i, r in enumerate(rows):
        ref, hyp = norm(r["reference"]), norm(r["prediction"])
        if not ref or not hyp:
            continue
        if "2" in hyp.split():
            any2 += 1
        out = jiwer.process_words(ref, hyp)
        rt, ht = out.references[0], out.hypotheses[0]
        hit = set()
        for ch in out.alignments[0]:
            if ch.type != "substitute":
                continue
            for a, b in zip(rt[ch.ref_start_idx:ch.ref_end_idx], ht[ch.hyp_start_idx:ch.hyp_end_idx]):
                k = f"{a}->{b}"
                if k in pairs:
                    hit.add(k)
        for k in hit:
            pairs[k].append(i)
    print(f"{label}: rows {len(rows)} | same references as Base file: {same} | outputs with a standalone 2: {any2} | "
          + " | ".join(f"{k}: {len(v)}" for k, v in pairs.items()))
    for i in pairs["to->2"][:2]:
        print(f"    row {i}  REF: {rows[i]['reference']}\n           OUT: {rows[i]['prediction']}")
