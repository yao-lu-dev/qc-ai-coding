"""Condition 3 · supervised baseline: text features + multinomial logistic regression (no LLM, no codebook).

Features (same text representation as the retrievers: [preceding question] + segment):
  sup-tfidf            TF-IDF, word 1-2 grams, sublinear tf, English stop words, terms in >= 2 training segments
  sup-qwen3-emb-0.6b   Qwen3-Embedding-0.6B vectors (data/emb/qwen3-emb-0.6b_<side>.npz, L2-normalised)

Training data = every coded segment of the same side from families outside the test fold (dev families included),
exactly the pool condition 2 retrieves from. A segment with several consensus codes contributes one training row
per code. Prediction = the single most probable code; scored with the same lenient match as the LLM runs.

C (inverse regularisation strength) is chosen per fit by grouped inner cross-validation over the TRAINING families
only (folds = families; at most 5 inner folds), maximising lenient percent agreement. Test families are never used
for any choice. Logistic regression is deterministic, so one run per condition (run-to-run stability = 1).

  python baseline.py full                     # 2 sides x 5 folds x 2 feature sets -> runs_baseline/
  python baseline.py curve --draws 5          # data-efficiency: 2/4/8/16 training families (nested random draws)
"""
import argparse, json, os, time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from retrieval import rep

FEATS = ("sup-tfidf", "sup-qwen3-emb-0.6b")
CS = (0.1, 1.0, 10.0, 100.0, 1000.0)
MODEL, EFFORT = "logreg", "na"
OUT = "runs_baseline"
SEED = 20260918
SIZES = (2, 4, 8, 16)


def load(side):
    return [json.loads(l) for l in open(f"data/segments_{side}.jsonl")]


def folds():
    return json.load(open("data/folds.json"))["folds"]


class Featurizer:
    def __init__(self, feat, side):
        self.feat = feat
        if feat == "sup-qwen3-emb-0.6b":
            z = np.load(f"data/emb/qwen3-emb-0.6b_{side}.npz")
            self.idx = {u: i for i, u in enumerate(z["uids"])}
            self.E = z["X"]

    def fit(self, units):
        if self.feat == "sup-tfidf":
            self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english")
            self.vec.fit([rep(u) for u in units])
        return self

    def X(self, units):
        if self.feat == "sup-tfidf":
            return self.vec.transform([rep(u) for u in units])
        return self.E[[self.idx[u["uid"]] for u in units]]


def expand(units):
    """one training row per consensus code"""
    rows = [(i, g) for i, u in enumerate(units) for g in u["gold"]]
    return np.array([i for i, _ in rows]), np.array([g for _, g in rows])


def fit_lr(X, units, C):
    ri, y = expand(units)
    clf = LogisticRegression(C=C, max_iter=5000)
    if len(set(y)) == 1:  # degenerate tiny training set
        return ("const", y[0])
    clf.fit(X[ri], y)
    return clf


def predict(clf, X):
    if isinstance(clf, tuple):
        return [clf[1]] * X.shape[0]
    return list(clf.predict(X))


def agree(units, preds):
    return float(np.mean([p in u["gold"] for u, p in zip(units, preds)]))


def choose_C(feat, side, train):
    """grouped inner CV over training families; returns (best C, {C: inner agreement})"""
    fams = sorted({u["family"] for u in train})
    k = min(5, len(fams))
    rng = np.random.default_rng(SEED)
    order = list(rng.permutation(fams))
    groups = [order[i::k] for i in range(k)]
    scores = {C: [] for C in CS}
    for g in groups:
        tr = [u for u in train if u["family"] not in g]
        va = [u for u in train if u["family"] in g]
        F = Featurizer(feat, side).fit(tr)
        Xtr, Xva = F.X(tr), F.X(va)
        for C in CS:
            scores[C].append((agree(va, predict(fit_lr(Xtr, tr, C), Xva)), len(va)))
    mean = {C: sum(a * n for a, n in v) / sum(n for _, n in v) for C, v in scores.items()}
    best = max(CS, key=lambda C: (round(mean[C], 6), -abs(np.log10(C) - 1)))  # ties -> closest to C=10
    return best, mean


def fit_predict(feat, side, train, test):
    C, inner = choose_C(feat, side, train)
    F = Featurizer(feat, side).fit(train)
    clf = fit_lr(F.X(train), train, C)
    return predict(clf, F.X(test)), C, inner


def cmd_full(a):
    os.makedirs(OUT, exist_ok=True)
    for side in a.sides:
        units = load(side)
        for f, fams in enumerate(folds()):
            test = [u for u in units if u["family"] in fams]
            train = [u for u in units if u["family"] not in fams]
            for feat in a.feats:
                t0 = time.time()
                preds, C, inner = fit_predict(feat, side, train, test)
                p = f"{OUT}/{side}__fold{f}__{feat}__{MODEL}__{EFFORT}__r0"
                with open(p + ".jsonl", "w") as fh:
                    for u, pr in zip(test, preds):
                        fh.write(json.dumps(dict(uid=u["uid"], doc=u["doc"], gold=u["gold"], pred=pr)) + "\n")
                meta = dict(side=side, fold=f, feat=feat, n_train_segments=len(train),
                            n_train_families=len({u["family"] for u in train}), n_test=len(test), C=C,
                            inner_agreement={str(k): round(v, 4) for k, v in inner.items()},
                            seconds=round(time.time() - t0, 1), totals=dict(cost=0.0))
                json.dump(meta, open(p + ".meta.json", "w"), indent=1)
                print(f"{side} fold{f} {feat:20s} C={C:<7g} test agreement={agree(test, preds):.3f} "
                      f"({len(test)} segs, {meta['seconds']}s)", flush=True)


def draws(n_draws):
    """nested random orderings of each fold's training families (saved so the GPT few-shot curve can reuse them)"""
    path = "results/data_efficiency_draws.json"
    if os.path.exists(path):
        d = json.load(open(path))
        if len(d["orders"][0]) >= n_draws:
            return d
    allfams = sorted({json.loads(l)["family"] for l in open("data/segments_child.jsonl")})
    orders = []
    for f, fams in enumerate(folds()):
        pool = [x for x in allfams if x not in fams]
        rng = np.random.default_rng(SEED + 100 * f)
        orders.append([[str(x) for x in rng.permutation(pool)] for _ in range(n_draws)])
    d = dict(seed=SEED, sizes=list(SIZES), note="orders[fold][draw] = random order of that fold's training families; "
             "a training set of n families = the first n of the order (nested: 2 in 4 in 8 in 16)", orders=orders)
    json.dump(d, open(path, "w"), indent=1)
    return d


def cmd_curve(a):
    D = draws(a.draws)
    out_dir = f"{OUT}/curve"
    os.makedirs(out_dir, exist_ok=True)
    for side in a.sides:
        units = load(side)
        for f in (a.folds if a.folds is not None else range(5)):
            fams = folds()[f]
            test = [u for u in units if u["family"] in fams]
            for d in range(a.draws):
                order = D["orders"][f][d]
                for n in SIZES:
                    keep = set(order[:n])
                    train = [u for u in units if u["family"] in keep]
                    for feat in a.feats:
                        p = f"{out_dir}/{side}__fold{f}__{feat}__n{n}__d{d}.jsonl"
                        if os.path.exists(p):
                            continue
                        t0 = time.time()
                        preds, C, _ = fit_predict(feat, side, train, test)
                        with open(p, "w") as fh:
                            for u, pr in zip(test, preds):
                                fh.write(json.dumps(dict(uid=u["uid"], doc=u["doc"], gold=u["gold"], pred=pr,
                                                         C=C, n_train_segments=len(train))) + "\n")
                        print(f"{side} fold{f} draw{d} n={n:2d} {feat:20s} C={C:<7g} "
                              f"agreement={agree(test, preds):.3f} ({len(train)} train segs, {time.time()-t0:.1f}s)",
                              flush=True)


def cmd_curve_report(a):
    """pooled (all 5 test folds) metrics per training size; mean and range over draws; 'all' = full training pool"""
    import metrics as M
    from summarize import load_run
    res = {}
    for side in a.sides:
        res[side] = {}
        for feat in a.feats:
            pts = {}
            for n in SIZES:
                per_draw = []
                for d in range(a.draws):
                    rows = []
                    for f in range(5):
                        p = f"{OUT}/curve/{side}__fold{f}__{feat}__n{n}__d{d}.jsonl"
                        rows += [json.loads(l) for l in open(p)]
                    P = M.pairs([dict(uid=x["uid"], doc=x["doc"], gold=x["gold"]) for x in rows],
                                {x["uid"]: x["pred"] for x in rows})
                    per_draw.append(M.summary(P))
                pts[str(n)] = {k: dict(mean=float(np.mean([s[k] for s in per_draw])),
                                       min=float(np.min([s[k] for s in per_draw])),
                                       max=float(np.max([s[k] for s in per_draw])))
                               for k in ("agreement", "cohen_kappa", "bp_kappa", "macro_psa")}
                pts[str(n)]["n_draws"] = len(per_draw)
            rows = load_run(side, range(5), feat, MODEL, EFFORT, 0, OUT)
            P = M.pairs([dict(uid=x["uid"], doc=x["doc"], gold=x["gold"]) for x in rows],
                        {x["uid"]: x["pred"] for x in rows})
            pts["all"] = {k: dict(mean=v, min=v, max=v) for k, v in M.summary(P).items()
                          if k in ("agreement", "cohen_kappa", "bp_kappa", "macro_psa")}
            res[side][feat] = pts
            print(side, feat, "  ".join(f"n={n}: {v['agreement']['mean']:.3f} "
                                        f"[{v['agreement']['min']:.3f}-{v['agreement']['max']:.3f}]"
                                        for n, v in pts.items()))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["full", "curve", "curve-report"])
    ap.add_argument("--sides", nargs="+", default=["child", "parent"])
    ap.add_argument("--feats", nargs="+", default=list(FEATS))
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="curve: only these folds (files already written are skipped)")
    a = ap.parse_args()
    {"full": cmd_full, "curve": cmd_curve, "curve-report": cmd_curve_report}[a.cmd](a)


if __name__ == "__main__":
    main()
