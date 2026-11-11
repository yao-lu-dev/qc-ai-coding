"""Paired comparison of two conditions + per-code disagreement profile.

  python compare.py --folds 0 3 4 --a zs --b knn-k8-qwen3-emb-0.6b
  python compare.py --folds 0 1 2 3 4 --a sup-qwen3-emb-0.6b --a-model logreg --a-effort na --a-dir runs_baseline --b zs

Per transcript: agreement averaged over the available runs of each condition; paired sign-flip
permutation test over transcripts (Execution Plan: "方法间比较用逐份配对的 permutation test").
"""
import argparse, json, random
from collections import defaultdict, Counter
import numpy as np
import codebook as cb
import metrics as M
from summarize import load_run


def per_doc(side, folds, cond, model, effort, d="runs"):
    acc = defaultdict(list)
    runs = [load_run(side, folds, cond, model, effort, r, d) for r in (0, 1, 2)]
    runs = [r for r in runs if r]
    for rows in runs:
        d = defaultdict(list)
        for x in rows:
            d[x["doc"]].append(x["pred"] in x["gold"])
        for doc, v in d.items():
            acc[doc].append(np.mean(v))
    return {doc: float(np.mean(v)) for doc, v in acc.items()}, runs


def perm_test(diffs, B=20000, seed=0):
    rng = random.Random(seed)
    obs = np.mean(diffs)
    cnt = 0
    for _ in range(B):
        s = np.mean([d if rng.random() < .5 else -d for d in diffs])
        cnt += abs(s) >= abs(obs) - 1e-12
    return obs, (cnt + 1) / (B + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--effort", default="medium")
    for x in ("a", "b"):  # per-condition overrides (e.g. a baseline in runs_baseline/ vs a GPT run in runs/)
        ap.add_argument(f"--{x}-model", default=None)
        ap.add_argument(f"--{x}-effort", default=None)
        ap.add_argument(f"--{x}-dir", default="runs")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {}
    for side in ("child", "parent"):
        A, runsA = per_doc(side, a.folds, a.a, a.a_model or a.model, a.a_effort or a.effort, a.a_dir)
        Bd, runsB = per_doc(side, a.folds, a.b, a.b_model or a.model, a.b_effort or a.effort, a.b_dir)
        docs = sorted(set(A) & set(Bd))
        diffs = [Bd[d] - A[d] for d in docs]
        obs, p = perm_test(diffs)
        wins = sum(x > 0 for x in diffs), sum(x < 0 for x in diffs)
        print(f"\n== {side}: {a.b} minus {a.a}, per-transcript mean diff = {obs*100:+.1f} pts, "
              f"permutation p = {p:.3f}, transcripts better/worse = {wins[0]}/{wins[1]} of {len(docs)}")
        # per-code profile from run 0 of each condition
        ct = cb.code_table(side)
        prof = {}
        for name, runs in ((a.a, runsA), (a.b, runsB)):
            rows = runs[0]
            P = M.pairs([dict(uid=x["uid"], doc=x["doc"], gold=x["gold"]) for x in rows],
                        {x["uid"]: x["pred"] for x in rows})
            prof[name] = M.psa_by_code(P)
        # codes with most total disagreement under condition a
        t = prof[a.a]
        worst = sorted(t.items(), key=lambda kv: -(kv[1]["human_only"] + kv[1]["ai_only"]))[:a.top]
        print(f"   codes with most disagreement ({a.a}, run 0): human-only = consensus used the code, AI did not; "
              "AI-only = AI used it, consensus did not")
        for k, v in worst:
            vb = prof[a.b].get(k, dict(psa=float('nan')))
            print(f"   [{k:6s}] {ct[k]['name'][:42]:42s} both={v['both']:3d} human-only={v['human_only']:3d} "
                  f"AI-only={v['ai_only']:3d} PSA={v['psa']:.2f} -> {a.b} PSA={vb['psa']:.2f}")
        # confusion pairs (consensus code -> AI code) under condition a
        conf = Counter()
        for x in runsA[0]:
            if x["pred"] not in x["gold"]:
                conf[(x["gold"][0], x["pred"])] += 1
        print("   most frequent (consensus -> AI) pairs:",
              "; ".join(f"{g}->{p} ({n})" for (g, p), n in conf.most_common(8)))
        out[side] = dict(mean_diff=obs, p=p, better=wins[0], worse=wins[1], n_docs=len(docs),
                         per_doc={d: dict(a=A[d], b=Bd[d]) for d in docs},
                         per_code={k: dict(a=prof[a.a].get(k), b=prof[a.b].get(k)) for k in set(prof[a.a]) | set(prof[a.b])},
                         confusions=[[g, p_, n] for (g, p_), n in conf.most_common(30)])
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
