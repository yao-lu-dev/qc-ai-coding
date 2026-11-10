"""Breakdowns of Level A agreement (mean over available runs):
  - by origin of the consensus code: original codebook code vs emerging code added in V1
  - by human coder (MAXQDA document group)
  - codes used by only some coders: how often the AI uses them in the other coders' transcripts

  python breakdown.py --folds 0 1 2 3 4 --conds zs knn-k8-qwen3-emb-0.6b
"""
import argparse, json
from collections import defaultdict, Counter
import numpy as np
import codebook as cb
from summarize import load_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", required=True)
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--dir", default="runs")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {}
    for side in ("child", "parent"):
        U = {json.loads(l)["uid"]: json.loads(l) for l in open(f"data/segments_{side}.jsonl")}
        ct = cb.code_table(side)
        added = {k for k, v in ct.items() if v["src"] == "v1-added"}
        # which coders ever used each code (all 22 families)
        users = defaultdict(set)
        for u in U.values():
            for g in u["gold"]:
                users[g].add(u["coder"])
        coders = sorted({u["coder"] for u in U.values()})
        partial = {k: sorted(v) for k, v in users.items() if len(v) < len(coders)}
        out[side] = {}
        for cond in a.conds:
            runs = [load_run(side, a.folds, cond, a.model, a.effort, r, a.dir) for r in (0, 1, 2)]
            runs = [r for r in runs if r]
            by_origin, by_coder = defaultdict(list), defaultdict(list)
            ai_partial = Counter()
            for rows in runs:
                for x in rows:
                    u = U[x["uid"]]
                    hit = x["pred"] in x["gold"]
                    by_origin["emerging" if any(g in added for g in x["gold"]) else "original"].append(hit)
                    by_coder[u["coder"]].append(hit)
                    p = x["pred"]
                    if p in partial and u["coder"] not in partial[p]:
                        ai_partial[(p, u["coder"])] += 1
            n = len(runs)
            res = dict(
                by_origin={k: dict(n=len(v) // n, agreement=float(np.mean(v))) for k, v in by_origin.items()},
                by_coder={k: dict(n=len(v) // n, agreement=float(np.mean(v))) for k, v in by_coder.items()},
                ai_uses_code_never_used_by_that_coder={f"{k[0]} in {k[1]}'s transcripts": round(v / n, 1)
                                                       for k, v in ai_partial.most_common()})
            out[side][cond] = res
            print(f"\n== {side} · {cond} ({n} runs)")
            for k, v in res["by_origin"].items():
                print(f"   consensus code is {k:9s}: n={v['n']:4d}  agreement {v['agreement']:.3f}")
            for k, v in sorted(res["by_coder"].items()):
                print(f"   coder {k:8s}: n={v['n']:4d}  agreement {v['agreement']:.3f}")
            top = list(res["ai_uses_code_never_used_by_that_coder"].items())[:8]
            print("   AI used a code that this coder never used (per run):", top)
        out[side]["codes_used_by_some_coders_only"] = {k: dict(name=ct[k]["name"], coders=v) for k, v in partial.items()}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
