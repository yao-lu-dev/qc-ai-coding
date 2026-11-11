"""Data-efficiency curve across methods on the SAME training families (draw 0 of results/data_efficiency_draws.json).

Rows per side: supervised baselines (draw 0 and mean of the 5 draws), GPT few-shot with the retrieval pool limited
to the first n training families (run 0), GPT zero-shot (needs no coded data; mean of 3 runs) as a reference.
Each point pools the 5 test folds (18 families). Paired permutation test (per transcript) of few-shot(n) vs zero-shot.

  python curve_report.py --out results/phase2_curve_all.json
"""
import argparse, json
import numpy as np
import metrics as M
from summarize import load_run
from compare import perm_test

SIZES = (2, 4, 8, 16)
KNN = "knn-k8-qwen3-emb-0.6b"
GPT = ("gpt-6.1-sol", "medium")


def stats(rows):
    P = M.pairs([dict(uid=x["uid"], doc=x["doc"], gold=x["gold"]) for x in rows], {x["uid"]: x["pred"] for x in rows})
    s = M.summary(P)
    return {k: s[k] for k in ("n", "agreement", "cohen_kappa", "bp_kappa", "macro_psa", "no_answer")}


def per_doc(rows):
    d = {}
    for x in rows:
        d.setdefault(x["doc"], []).append(x["pred"] in x["gold"])
    return {k: float(np.mean(v)) for k, v in d.items()}


def base_rows(side, feat, n, d):
    rows = []
    for f in range(5):
        rows += [json.loads(l) for l in open(f"runs_baseline/curve/{side}__fold{f}__{feat}__n{n}__d{d}.jsonl")]
    return rows


def cost(side, cond, r=0):
    c = 0.0
    for f in range(5):
        c += json.load(open(f"runs/{side}__fold{f}__{cond}__{GPT[0]}__{GPT[1]}__r{r}.meta.json"))["totals"]["cost"]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {}
    for side in ("child", "parent"):
        zs_runs = [load_run(side, range(5), "zs", *GPT, r) for r in range(3)]
        zs = {k: float(np.mean([stats(r)[k] for r in zs_runs])) for k in ("agreement", "cohen_kappa", "macro_psa")}
        zs_doc = {doc: float(np.mean([per_doc(r)[doc] for r in zs_runs])) for doc in per_doc(zs_runs[0])}
        res = dict(zero_shot_mean3=zs, points={})
        for n in list(SIZES) + ["all"]:
            pt = {}
            if n == "all":
                kr = load_run(side, range(5), KNN, *GPT, 0)
                pt["few_shot_r0"] = stats(kr)
                pt["few_shot_mean3"] = float(np.mean([stats(load_run(side, range(5), KNN, *GPT, r))["agreement"]
                                                      for r in range(3)]))
                pt["few_shot_cost_r0"] = cost(side, KNN)
                for feat in ("sup-tfidf", "sup-qwen3-emb-0.6b"):
                    pt[feat] = stats(load_run(side, range(5), feat, "logreg", "na", 0, "runs_baseline"))
            else:
                kr = load_run(side, range(5), f"{KNN}-pool{n}d0", *GPT, 0)
                if kr is None:
                    continue
                pt["few_shot_r0"] = stats(kr)
                pt["few_shot_cost_r0"] = cost(side, f"{KNN}-pool{n}d0")
                for feat in ("sup-tfidf", "sup-qwen3-emb-0.6b"):
                    pt[feat + "_draw0"] = stats(base_rows(side, feat, n, 0))
                    pt[feat + "_mean5"] = float(np.mean([stats(base_rows(side, feat, n, d))["agreement"]
                                                         for d in range(5)]))
            kd = per_doc(kr)
            docs = sorted(set(kd) & set(zs_doc))
            diffs = [kd[x] - zs_doc[x] for x in docs]
            obs, p = perm_test(diffs)
            pt["few_shot_minus_zero_shot"] = dict(mean_diff_per_transcript=obs, p=p,
                                                  better=sum(x > 0 for x in diffs), worse=sum(x < 0 for x in diffs))
            res["points"][str(n)] = pt
            e = pt.get("sup-qwen3-emb-0.6b_draw0", pt.get("sup-qwen3-emb-0.6b"))
            print(f"{side:6s} n={str(n):3s} few-shot {pt['few_shot_r0']['agreement']:.3f} "
                  f"(vs zero-shot {zs['agreement']:.3f}: {obs*100:+.1f} pts, p={p:.3f}, "
                  f"{pt['few_shot_minus_zero_shot']['better']}/{pt['few_shot_minus_zero_shot']['worse']})  "
                  f"emb-LR {e['agreement']:.3f}  cost ${pt['few_shot_cost_r0']:.2f}")
        out[side] = res
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
