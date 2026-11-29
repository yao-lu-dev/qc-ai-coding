"""Condition 4 main run (2026-11-29): the fine-tuned Qwen (trained on 16 families, prompt variant full-nosrc,
no thinking) against GPT-6.1 Sol and untuned Qwen on the same 6 test families (folds 3+4).

  python tools/holdout_compare.py                 # seed 0
  python tools/holdout_compare.py --seeds 0 1     # each seed, then their mean

Agreement = predicted code is one of the consensus codes (Level A, as everywhere else).
  * GPT zero-shot / few-shot: mean of its 3 runs, from the per-transcript agreements of the Phase 1 report
    (results/phase1_gpt_v1_18fam_compare.json; pooled = segment-weighted mean over the 6 transcripts)
  * Qwen zero-shot / few-shot (thinking, 1 run each): runs/<side>__fold{3,4}__{zs|knn-...}__qwen3.8-27b__xhigh__r0
Paired tests: per transcript (6 per side) sign-flip permutation test, as in the Phase 1-3 reports; against the
single-run Qwen conditions also an exact McNemar test on the same segments.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from math import comb

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from summarize import load_run  # noqa: E402

FOLDS = (3, 4)
FT = "ft-full-nosrc"
OTHERS = [("GPT-6.1 zero-shot", "gpt", "a"), ("GPT-6.1 few-shot", "gpt", "b"),
          ("Qwen zero-shot", "zs", None), ("Qwen few-shot", "knn-k8-qwen3-emb-0.6b", None)]


def signflip(diff, n=20000):
    diff = np.asarray(diff, float)
    rng = np.random.default_rng(0)
    null = np.abs([(diff * rng.choice([-1, 1], len(diff))).mean() for _ in range(n)])
    return float(np.mean(null >= abs(diff.mean()) - 1e-12))


def mcnemar(a, b):
    """exact two-sided McNemar on paired booleans"""
    n10 = int(np.sum(a & ~b)); n01 = int(np.sum(~a & b)); n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return n10, n01, p


def per_doc(rows, ok):
    by = defaultdict(list)
    for r, o in zip(rows, ok):
        by[r["doc"]].append(o)
    return {d: (float(np.mean(v)), len(v)) for d, v in by.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    gpt = json.load(open("results/phase1_gpt_v1_18fam_compare.json"))
    out = []
    for side in ("child", "parent"):
        fts = {s: load_run(side, FOLDS, FT, "qwen3.8-27b", "nothink", s) for s in a.seeds}
        fts = {s: r for s, r in fts.items() if r is not None}
        if not fts:
            print(f"{side}: no fine-tuned runs yet"); continue
        for s, rows in fts.items():
            ok = np.array([r["pred"] in r["gold"] for r in rows])
            pd_ft = per_doc(rows, ok)
            docs = sorted(pd_ft)
            uid_ok = {r["uid"]: o for r, o in zip(rows, ok)}
            rec = dict(side=side, seed=s, n=len(rows), n_docs=len(docs), ft_agreement=float(ok.mean()),
                       parse_fail=sum(r["pred"] is None for r in rows),
                       retried=sum(r.get("attempts", 1) > 1 for r in rows), vs={})
            print(f"\n{side} seed {s}: fine-tuned Qwen {ok.mean():.3f} (n={len(rows)}, {len(docs)} transcripts, "
                  f"parse failures {rec['parse_fail']})")
            for label, cond, key in OTHERS:
                if cond == "gpt":
                    pdo = {d: gpt[side]["per_doc"][d][key] for d in docs}
                    pooled = sum(pdo[d] * pd_ft[d][1] for d in docs) / len(rows)
                    mc = None
                else:
                    orows = load_run(side, FOLDS, cond, "qwen3.8-27b", "xhigh", 0)
                    if orows is None:
                        continue
                    ook = {r["uid"]: r["pred"] in r["gold"] for r in orows}
                    assert set(ook) == set(uid_ok), f"{cond}: different segments"
                    pdo = {d: v for d, (v, _) in per_doc(orows, [ook[r["uid"]] for r in orows]).items()}
                    pooled = float(np.mean(list(ook.values())))
                    uids = sorted(uid_ok)
                    mc = mcnemar(np.array([uid_ok[u] for u in uids]), np.array([ook[u] for u in uids]))
                diff = [pd_ft[d][0] - pdo[d] for d in docs]
                v = dict(agreement=pooled, diff_pooled=float(ok.mean() - pooled), per_doc_mean_diff=float(np.mean(diff)),
                         better=int(sum(x > 0 for x in diff)), worse=int(sum(x < 0 for x in diff)),
                         p_signflip=signflip(diff))
                if mc:
                    v.update(ft_only_right=mc[0], other_only_right=mc[1], p_mcnemar=mc[2])
                rec["vs"][label] = v
                extra = f", McNemar {mc[0]} vs {mc[1]} p={mc[2]:.3f}" if mc else ""
                print(f"  vs {label:18s} {pooled:.3f}  diff {v['diff_pooled']:+.3f}  per-transcript "
                      f"{v['better']} better / {v['worse']} worse, p={v['p_signflip']:.3f}{extra}")
            out.append(rec)
        if len(fts) > 1:
            m = np.mean([np.mean([r["pred"] in r["gold"] for r in rows]) for rows in fts.values()])
            print(f"{side}: mean over seeds {sorted(fts)}: {m:.3f}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
