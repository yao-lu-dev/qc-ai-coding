"""Symmetric agreement metrics for Level A (one AI code per human segment; human gold = set of 1-3 codes).

AI is treated as another coder: nothing here assumes the human consensus is correct.

Per unit, `hit` = AI code is one of the consensus codes (lenient match for the ~4.5% multi-code segments).
For the chance-corrected coefficients each unit is reduced to a pair (human, ai):
  human = ai if hit else the first consensus code;  an unparseable / missing AI answer is the category "<none>".

percent agreement  = mean(hit)                                   (MAXQDA segment-level agreement rate)
Cohen's kappa      = (po - pe) / (1 - pe), pe from the two coders' marginals
Brennan-Prediger   = (po - 1/q) / (1 - 1/q), q = number of distinct codes used by either coder in the
                     evaluated set (MAXQDA's segment-level kappa, Brennan & Prediger 1981)
macro PSA (=macro-F1) = mean over codes used by either coder of positive specific agreement 2a/(2a+b+c)
AI-only / human-only = per-code disagreement in each direction (no direction is called an error)
CI: cluster bootstrap over transcripts (documents).
"""
from collections import Counter, defaultdict
import random
import numpy as np

NONE = "<none>"


def pairs(units, preds):
    """units: list of dict(uid, doc, gold[list]); preds: dict uid -> code or None."""
    out = []
    for u in units:
        p = preds.get(u["uid"]) or NONE
        hit = p in u["gold"]
        h = p if hit else u["gold"][0]
        out.append((u["doc"], h, p, hit))
    return out


def _po(P):
    return sum(x[3] for x in P) / len(P) if P else float("nan")


def cohen_kappa(P):
    n = len(P)
    if not n:
        return float("nan")
    ch, ca = Counter(x[1] for x in P), Counter(x[2] for x in P)
    pe = sum(ch[k] * ca.get(k, 0) for k in ch) / (n * n)
    po = _po(P)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def bp_kappa(P):
    q = len({x[1] for x in P} | ({x[2] for x in P} - {NONE}))
    po = _po(P)
    return (po - 1 / q) / (1 - 1 / q) if q > 1 else float("nan")


def psa_by_code(P):
    a, b, c = Counter(), Counter(), Counter()  # both, human-only, ai-only
    for _, h, p, hit in P:
        if hit:
            a[h] += 1
        else:
            b[h] += 1
            if p != NONE:
                c[p] += 1
    codes = set(a) | set(b) | set(c)
    return {k: dict(both=a[k], human_only=b[k], ai_only=c[k],
                    psa=(2 * a[k] / (2 * a[k] + b[k] + c[k]))) for k in codes}


def macro_psa(P):
    t = psa_by_code(P)
    return float(np.mean([v["psa"] for v in t.values()])) if t else float("nan")


def summary(P):
    return dict(n=len(P), agreement=_po(P), cohen_kappa=cohen_kappa(P), bp_kappa=bp_kappa(P),
                macro_psa=macro_psa(P), no_answer=sum(x[2] == NONE for x in P) / max(1, len(P)))


def cluster_bootstrap(P, stat, B=2000, seed=0):
    by = defaultdict(list)
    for x in P:
        by[x[0]].append(x)
    docs = sorted(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(B):
        samp = [x for d in (rng.choice(docs) for _ in docs) for x in by[d]]
        vals.append(stat(samp))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def full_report(units, preds, B=2000):
    P = pairs(units, preds)
    s = summary(P)
    for k, f in (("agreement", _po), ("cohen_kappa", cohen_kappa), ("bp_kappa", bp_kappa), ("macro_psa", macro_psa)):
        s[k + "_ci"] = cluster_bootstrap(P, f, B=B)
    return s


def run_to_run(pred_runs):
    """pred_runs: list of dict uid->code. Mean pairwise exact agreement between runs + Fleiss-free summary."""
    if len(pred_runs) < 2:
        return float("nan")
    uids = set.intersection(*(set(r) for r in pred_runs))
    vals = []
    for i in range(len(pred_runs)):
        for j in range(i + 1, len(pred_runs)):
            vals.append(np.mean([pred_runs[i][u] == pred_runs[j][u] for u in uids]))
    return float(np.mean(vals))
