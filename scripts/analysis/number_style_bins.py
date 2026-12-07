"""How each system writes each number of the FLEURS test references: digits, words, or lost.

Stored beam-1 predictions only. Method:
  1. Reference and output are lowercased, thousands separators removed, decimal points
     between digits kept inside the token, everything else outside [a-z0-9] turned to spaces.
  2. Number spans in the reference: maximal runs of the repo's number words (with "and"
     between two number words), and single tokens that contain a digit.
  3. jiwer word alignment; the output segment of a span is everything between the output
     words aligned to the span's first and last aligned reference word.
  4. Value key = repo inverse_normalize_number_words(text), "and" and spaces removed.
     same value  <=> key(output segment) == key(reference span).
     digits = same value, segment has a digit and no number word; words = same value, no digit;
     mixed = same value, both; lost = different value or nothing aligned.
"""
import sys, os, json, re, collections
sys.path.insert(0, ".")
import jiwer, spacy
from data_prep import text_preprocessing as tp
inn = tp.inverse_normalize_number_words
NUMW = set(tp._NUMBER_TOKENS)
ONES = {"two", "three", "four", "five", "six", "seven", "eight", "nine"}
ORD_RE = re.compile(r"^\d+(st|nd|rd|th)$")

def norm(t):
    t = (t or "").lower()
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"(?<=\d)\.(?=\d)", "DOT", t)
    t = re.sub(r"[^a-zA-Z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip().replace("DOT", "dot")

def key(tokens):
    c = inn(" ".join(tokens)).lower().split()
    return "".join(w for w in c if w != "and")

def spans(tokens):
    out = []; i = 0; n = len(tokens)
    while i < n:
        t = tokens[i]
        if t in NUMW:
            j = i + 1
            while j < n:
                if tokens[j] in NUMW: j += 1; continue
                if tokens[j] == "and" and j + 1 < n and tokens[j + 1] in NUMW: j += 1; continue
                break
            out.append((i, j, "words")); i = j
        elif re.search(r"\d", t):
            out.append((i, i + 1, "digits")); i += 1
        else:
            i += 1
    return out

def bin_of(tokens, form, one_use=None):
    k = key(tokens)
    if form == "words" and tokens == ["one"]:
        return "one, numeral use" if one_use == "num" else "one, other uses"
    if ORD_RE.match(k): return "ordinals"
    if not re.fullmatch(r"\d+", k): return "other"
    if form == "words" and len(inn(" ".join(tokens)).split()) != 1: return "other"
    v = int(k)
    if v == 0: return "other"
    if v == 1: return "one, numeral use" if form == "digits" else "other"
    if v <= 9: return "2 to 9"
    if v <= 19: return "10 to 19"
    if v < 100: return "round tens 20 to 90" if v % 10 == 0 else "21 to 99, not round"
    if v < 1000: return "100 to 999"
    if 1100 <= v <= 2099: return "year-like 1100 to 2099"
    return "1000 and above, not year-like"

BINS = ["one, numeral use", "one, other uses", "2 to 9", "10 to 19", "round tens 20 to 90", "21 to 99, not round",
        "100 to 999", "year-like 1100 to 2099", "1000 and above, not year-like", "ordinals", "other"]
SYS = [("Base", "sft_preprocessed_full_v1", "base"), ("SFT", "sft_preprocessed_full_v1", "sft"),
       ("DPO", "dpo_full_v4", "dpo"), ("GRPO", "grpo_fix_both_1ep", "grpo"),
       ("SFT+AMI", "sft_fleurs_ami_raw_v1", "sft"), ("DPO+AMI", "dpo_fleurs_ami_v1", "dpo"),
       ("GRPO+AMI", "grpo_fleurs_ami_fix_1ep", "grpo")]
P = {}
refs = None
for name, d, k in SYS:
    rows = [json.loads(l) for l in open(f"outputs/{d}/{k}_predictions.jsonl")]
    r = [x["reference"] for x in rows]
    if refs is None: refs = r
    assert r == refs, name
    P[name] = [x["prediction"] for x in rows]
print("rows", len(refs), "| same references in every file: True")

nlp = spacy.load("en_core_web_sm")
def one_uses(sent_tokens):
    doc = nlp(" ".join(sent_tokens))
    return ["num" if (t.pos_ == "NUM" and t.dep_ == "nummod") else "other" for t in doc if t.text == "one"]

occ = []   # one record per reference number span
for i, ref in enumerate(refs):
    rt = norm(ref).split()
    sp = spans(rt)
    if not sp: continue
    uses = one_uses(rt); n_one = rt.count("one"); seen_one = 0
    one_idx = {}
    for j, t in enumerate(rt):
        if t == "one":
            one_idx[j] = uses[seen_one] if len(uses) == n_one else "other"; seen_one += 1
    segs = {}
    for name in P:
        ht = norm(P[name][i]).split()
        m = {}
        if rt and ht:
            out = jiwer.process_words(" ".join(rt), " ".join(ht))
            for ch in out.alignments[0]:
                if ch.type in ("equal", "substitute"):
                    for a, b in zip(range(ch.ref_start_idx, ch.ref_end_idx), range(ch.hyp_start_idx, ch.hyp_end_idx)):
                        m[a] = b
        segs[name] = (ht, m)
    for a, b, form in sp:
        toks = rt[a:b]
        rec = {"row": i, "span": " ".join(toks), "form": form,
               "bin": bin_of(toks, form, one_idx.get(a) if toks == ["one"] else None), "key": key(toks), "out": {}}
        for name, (ht, m) in segs.items():
            js = [m[x] for x in range(a, b) if x in m]
            if js:
                lo, hi = min(js), max(js)
                used = set(m.values())
                numberish = lambda t: t in NUMW or t == "and" or bool(re.search(r"\d", t))
                # a number written in several words against a one-token reference shows up as
                # insertions next to the aligned word: take those in as well
                while lo - 1 >= 0 and (lo - 1) not in used and numberish(ht[lo - 1]): lo -= 1
                while hi + 1 < len(ht) and (hi + 1) not in used and numberish(ht[hi + 1]): hi += 1
                seg = ht[lo:hi + 1]
            else:
                seg = []
            same = bool(seg) and key(seg) == rec["key"]
            hasd = any(re.search(r"\d", t) for t in seg); hasw = any(t in NUMW for t in seg)
            cat = "lost" if not same else ("digits" if hasd and not hasw else ("words" if not hasd else "mixed"))
            rec["out"][name] = {"seg": " ".join(seg), "cat": cat}
        occ.append(rec)
RESULTS = os.environ.get("HELDOUT_RESULTS", os.path.expanduser("~/heldout_results"))
json.dump(occ, open(os.path.join(RESULTS, "number_style_bins.json"), "w"))
print("number spans in the references:", len(occ), "| written as words:", sum(o["form"] == "words" for o in occ),
      "| written as digits:", sum(o["form"] == "digits" for o in occ), "| rows with at least one:", len({o["row"] for o in occ}))

def table(form):
    print(f"\n#### Reference writes the number as {form}\n")
    print("Each cell: digits / words / mixed / lost.\n")
    print("| Kind of number | Cases | " + " | ".join(P) + " |")
    print("|---|---|" + "---|" * len(P))
    for b in BINS:
        sel = [o for o in occ if o["bin"] == b and o["form"] == form]
        if not sel: continue
        cells = []
        for name in P:
            c = collections.Counter(o["out"][name]["cat"] for o in sel)
            cells.append(f"{c['digits']} / {c['words']} / {c['mixed']} / {c['lost']}")
        print(f"| {b} | {len(sel)} | " + " | ".join(cells) + " |")
table("words"); table("digits")

print("\n#### Share written as digits among recovered cases (digits / (digits + words)), reference in words\n")
print("| Kind of number | " + " | ".join(P) + " |")
print("|---|" + "---|" * len(P))
for b in BINS:
    sel = [o for o in occ if o["bin"] == b and o["form"] == "words"]
    if not sel: continue
    cells = []
    for name in P:
        c = collections.Counter(o["out"][name]["cat"] for o in sel)
        tot = c["digits"] + c["words"]
        cells.append(f"{c['digits']}/{tot}" + (f" ({100*c['digits']/tot:.0f}%)" if tot else ""))
    print(f"| {b} | " + " | ".join(cells) + " |")

def share(form):
    print(f"\n#### Share written as digits among recovered cases, digits / (digits + words), reference in {form}\n")
    print("| Kind of number | " + " | ".join(P) + " |")
    print("|---|" + "---|" * len(P))
    for b in BINS:
        sel = [o for o in occ if o["bin"] == b and o["form"] == form]
        if not sel: continue
        cells = []
        for name in P:
            c = collections.Counter(o["out"][name]["cat"] for o in sel)
            tot = c["digits"] + c["words"]
            cells.append(f"{c['digits']}/{tot}" + (f" ({100*c['digits']/tot:.0f}%)" if tot else ""))
        print(f"| {b} | " + " | ".join(cells) + " |")
share("digits")
print("\n#### Examples, reference in digits, where Base and DPO use different forms\n")
for b in BINS:
    sel = [o for o in occ if o["bin"] == b and o["form"] == "digits" and {o["out"]["Base"]["cat"], o["out"]["DPO"]["cat"]} == {"words", "digits"}]
    if sel:
        print(f"- **{b}** ({len(sel)} cases)")
        for o in sel[:3]:
            print(f"    - row {o['row']}, reference \"{o['span']}\": " + "; ".join(f"{n} \"{o['out'][n]['seg']}\"" for n in P))
print("\n#### Examples where systems differ (reference in words)\n")
for b in BINS:
    sel = [o for o in occ if o["bin"] == b and o["form"] == "words"
           and len({o["out"][n]["cat"] for n in ("Base", "SFT", "DPO", "GRPO")} - {"lost"}) > 1]
    print(f"- **{b}** ({len(sel)} cases where Base, SFT, DPO, GRPO do not all use the same form)")
    for o in sel[:3]:
        print(f"    - row {o['row']}, reference \"{o['span']}\": " + "; ".join(f"{n} \"{o['out'][n]['seg']}\"" for n in P))

print("\n#### Item 4: would the reward have distinguished Base's wording from the digits?\n")
tok = lambda s: inn(s).lower().split()
for target in ("DPO", "GRPO", "DPO+AMI", "GRPO+AMI", "SFT"):
    eq = collections.Counter(); ex = []
    for o in occ:
        base, t = o["out"]["Base"], o["out"][target]
        if base["cat"] != "words": continue
        same_tokens = tok(base["seg"]) == tok(inn(o["span"]))
        eq[("canon equal" if same_tokens else "canon differs", t["cat"])] += 1
        if not same_tokens and len(ex) < 4: ex.append((o["row"], o["span"], base["seg"], tok(base["seg"]), tok(inn(o["span"])), t["seg"]))
    print(f"- {target}: Base writes words (same value) in {sum(eq.values())} cases. "
          + "; ".join(f"{a}, {target} {b}: {n}" for (a, b), n in sorted(eq.items())))
    if target == "DPO":
        for e in ex: print("    - canon differs e.g. row", e[0], "| ref:", e[1], "| Base:", e[2], "->", e[3], "| reference canon:", e[4], "| DPO:", e[5])
# where DPO/GRPO write digits but Base does not write digits
for target in ("DPO", "GRPO"):
    c = collections.Counter(); 
    for o in occ:
        if o["out"][target]["cat"] == "digits" and o["out"]["Base"]["cat"] != "digits":
            c[(o["form"], o["bin"], o["out"]["Base"]["cat"])] += 1
    print(f"- {target} writes digits where Base does not: {sum(c.values())} cases:", dict(c))

# ---- reward test: does the reward tell Base's own output from the same output with digits? ----
from evaluation.metrics import compute_reference_aware_reward_details as R
fmt = tp.format_sft_target_v1
diff = collections.Counter(); comp = collections.Counter(); n = 0; exs = []
for i, ref in enumerate(refs):
    base = P["Base"][i]
    digit_version = inn(base)
    if digit_version == base: continue
    n += 1
    target = fmt(ref)
    a, b = R(target, base), R(target, digit_version)
    d = b["reward"] - a["reward"]
    diff["higher with digits" if d > 1e-9 else ("lower with digits" if d < -1e-9 else "equal")] += 1
    if abs(d) > 1e-9:
        for k in ("number_score", "entity_score", "punctuation_score", "disfluency_score", "edit_error_score", "reference_aware_wer", "unseen_symbol_rate"):
            if abs(a[k] - b[k]) > 1e-9: comp[k] += 1
        if len(exs) < 4: exs.append((i, round(d, 4), base[:110], digit_version[:110], {k: (round(a[k], 3), round(b[k], 3)) for k in ("entity_score", "number_score", "punctuation_score", "reference_aware_wer") if abs(a[k] - b[k]) > 1e-9}))
print(f"\n#### Reward test on Base outputs: original wording against the same output with every number word turned into digits\n")
print(f"- Base outputs that contain a number word: {n}. Reward against the formatted reference: " + ", ".join(f"{k} {v}" for k, v in diff.items()))
print("- components that differ in the unequal cases:", dict(comp))
for e in exs: print("    - row", e[0], "reward change", e[1], "|", e[2], "=>", e[3], "|", e[4])
