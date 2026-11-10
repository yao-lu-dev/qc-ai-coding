"""Pooled results table for a set of folds: per side x condition, mean over runs (each run pooled over folds),
95% cluster-bootstrap CI from run 0, run-to-run stability, cost.

  python summarize.py --folds 0 3 4 --conds zs knn-k8-qwen3-emb-0.6b --effort medium
"""
import argparse, glob, json, os
import numpy as np
import metrics as M


def load_run(side, folds, cond, model, effort, r, d="runs"):
    rows = []
    for f in folds:
        p = f"{d}/{side}__fold{f}__{cond}__{model}__{effort}__r{r}.jsonl"
        if not os.path.exists(p):
            return None
        rows += [json.loads(l) for l in open(p)]
    return rows


def cost_of(side, folds, cond, model, effort, r, d="runs"):
    c = 0.0
    for f in folds:
        p = f"{d}/{side}__fold{f}__{cond}__{model}__{effort}__r{r}.meta.json"
        if os.path.exists(p):
            c += json.load(open(p))["totals"]["cost"]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", required=True)
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dir", default="runs")
    a = ap.parse_args()
    table = []
    for side in ("child", "parent"):
        for cond in a.conds:
            runs = []
            for r in (0, 1, 2):
                rows = load_run(side, a.folds, cond, a.model, a.effort, r, a.dir)
                if rows:
                    runs.append(rows)
            if not runs:
                continue
            per_run = []
            for rows in runs:
                units = [dict(uid=x["uid"], doc=x["doc"], gold=x["gold"]) for x in rows]
                per_run.append((units, {x["uid"]: x["pred"] for x in rows}))
            sums = [M.summary(M.pairs(u, p)) for u, p in per_run]
            u0, p0 = per_run[0]
            P0 = M.pairs(u0, p0)
            ci = {k: M.cluster_bootstrap(P0, f, B=a.B) for k, f in
                  (("agreement", M._po), ("cohen_kappa", M.cohen_kappa), ("bp_kappa", M.bp_kappa), ("macro_psa", M.macro_psa))}
            stab = M.run_to_run([p for _, p in per_run])
            row = dict(side=side, cond=cond, n=sums[0]["n"], n_runs=len(runs),
                       docs=len({x["doc"] for x in u0}),
                       **{k: float(np.mean([s[k] for s in sums])) for k in ("agreement", "cohen_kappa", "bp_kappa", "macro_psa")},
                       agreement_runs=[round(s["agreement"], 4) for s in sums],
                       ci_r0=ci, stability=stab,
                       cost=sum(cost_of(side, a.folds, cond, a.model, a.effort, r, a.dir) for r in range(len(runs))))
            table.append(row)
            print(f"{side:6s} {cond:24s} n={row['n']:4d} runs={row['n_runs']} agree={row['agreement']:.3f} "
                  f"[{ci['agreement'][0]:.3f},{ci['agreement'][1]:.3f}] k={row['cohen_kappa']:.3f} "
                  f"BP={row['bp_kappa']:.3f} mPSA={row['macro_psa']:.3f} stab={stab:.3f} "
                  f"runs={row['agreement_runs']} ${row['cost']:.2f}")
    if a.out:
        json.dump(table, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
