"""Evaluate Level A run files.

  python evaluate.py runs/child__dev__zs__*.jsonl          # one row per file
  python evaluate.py --pool 'runs/child__fold*__zs__gpt-6.1-sol__low__r0.jsonl'   # pool folds into one row
"""
import argparse, glob, json
from collections import defaultdict
import metrics as M


def load(path):
    rows = [json.loads(l) for l in open(path)]
    units = [dict(uid=r["uid"], doc=r["doc"], gold=r["gold"]) for r in rows]
    preds = {r["uid"]: r["pred"] for r in rows}
    return units, preds


def fmt(s):
    ci = lambda k: f"[{s[k+'_ci'][0]:.2f},{s[k+'_ci'][1]:.2f}]" if k + "_ci" in s else ""
    return (f"n={s['n']:5d}  agree={s['agreement']:.3f} {ci('agreement')}  "
            f"kappa={s['cohen_kappa']:.3f} {ci('cohen_kappa')}  BP={s['bp_kappa']:.3f}  "
            f"macroPSA={s['macro_psa']:.3f}  none={s['no_answer']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--pool", action="append", default=[])
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    for f in a.files:
        u, p = load(f)
        print(f.split("/")[-1][:90].ljust(90), fmt(M.full_report(u, p, B=a.B)))
    for pat in a.pool:
        U, Pd = [], {}
        for f in sorted(glob.glob(pat)):
            u, p = load(f); U += u; Pd.update(p)
        print(("POOLED " + pat)[:90].ljust(90), fmt(M.full_report(U, Pd, B=a.B)))


if __name__ == "__main__":
    main()
