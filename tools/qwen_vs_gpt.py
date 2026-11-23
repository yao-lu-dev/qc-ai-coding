"""Qwen3.8-27B (1 run) vs GPT-6.1 Sol (mean of 3 runs) on the 18 test families, per side and condition.

Pooled agreement / kappas with a cluster-bootstrap CI (summarize.py), then a paired comparison per transcript:
Qwen agreement minus GPT's mean agreement (results/phase1_gpt_v1_18fam_compare.json, per_doc a = zero-shot,
b = few-shot), sign-flip permutation test as in the Phase 1-2 reports.

  python tools/qwen_vs_gpt.py --conds zs knn-k8-qwen3-emb-0.6b
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import metrics as M  # noqa: E402
from summarize import load_run  # noqa: E402

GPT_KEY = {"zs": "a", "knn-k8-qwen3-emb-0.6b": "b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", default=["zs", "knn-k8-qwen3-emb-0.6b"])
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    gpt_cmp = json.load(open("results/phase1_gpt_v1_18fam_compare.json"))
    gpt_main = {(r["side"], r["cond"]): r for r in json.load(open("results/phase1_gpt_v1_18fam.json"))}
    out = []
    for side in ("child", "parent"):
        for cond in a.conds:
            rows = load_run(side, range(5), cond, a.model, a.effort, 0)
            if rows is None:
                continue
            ok = np.array([r["pred"] in r["gold"] for r in rows])
            by = defaultdict(list)
            for r, o in zip(rows, ok):
                by[r["doc"]].append(o)
            per = gpt_cmp[side]["per_doc"]
            diff = np.array([np.mean(by[d]) - per[d][GPT_KEY[cond]] for d in sorted(by)])
            rng = np.random.default_rng(0)
            null = np.abs([(diff * rng.choice([-1, 1], len(diff))).mean() for _ in range(20000)])
            p = float(np.mean(null >= abs(diff.mean())))
            g = gpt_main[(side, cond)]
            toks = [r["usage"]["output_tokens"] for r in rows]
            rec = dict(side=side, cond=cond, n=len(rows), qwen_agreement=float(ok.mean()),
                       gpt_agreement_mean3=g["agreement"], gpt_cohen_kappa=g["cohen_kappa"],
                       per_doc_mean_diff=float(diff.mean()), better=int((diff > 0).sum()), worse=int((diff < 0).sum()),
                       p_signflip=p, parse_fail=sum(r["pred"] is None for r in rows),
                       retried=sum(r.get("attempts", 1) > 1 for r in rows),
                       output_tokens_mean=float(np.mean(toks)), output_tokens_median=float(np.median(toks)),
                       output_tokens_max=int(max(toks)))
            out.append(rec)
            print(f"{side:6s} {cond:24s} n={len(rows)}  Qwen {ok.mean():.3f}  GPT {g['agreement']:.3f}  "
                  f"per-doc diff {diff.mean():+.3f} ({rec['better']} better / {rec['worse']} worse, p={p:.3f})  "
                  f"tokens mean {np.mean(toks):.0f} median {np.median(toks):.0f} max {max(toks)}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
