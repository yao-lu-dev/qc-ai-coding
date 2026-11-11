"""Run a list of Level A jobs sequentially with a hard spending cap.

  python batch.py --cond zs --folds 0 3 4 --runs 0 1 2 --effort medium --cap 30
"""
import argparse, glob, json, subprocess, sys


def spent(pattern="runs/*.meta.json", exclude_dev=True):
    tot = 0.0
    for p in glob.glob(pattern):
        m = json.load(open(p))
        if exclude_dev and m["split"] == "dev":
            continue
        tot += m["totals"]["cost"]
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True)
    ap.add_argument("--folds", type=int, nargs="+", required=True)
    ap.add_argument("--runs", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sides", nargs="+", default=["child", "parent"])
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--retriever", default="tfidf")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--cap", type=float, required=True, help="stop when total non-dev spend (USD) exceeds this")
    ap.add_argument("--pool-ns", type=int, nargs="+", default=[0],
                    help="data-efficiency: training-family counts for the knn pool (0 = all)")
    ap.add_argument("--pool-draw", type=int, default=0)
    a = ap.parse_args()
    for n in a.pool_ns:
        for r in a.runs:
            for side in a.sides:
                for f in a.folds:
                    s = spent()
                    if s > a.cap:
                        sys.exit(f"STOP: spent ${s:.2f} > cap ${a.cap}")
                    cmd = [sys.executable, "run_openai.py", "--side", side, "--split", f"fold:{f}", "--cond", a.cond,
                           "--effort", a.effort, "--run", str(r), "--workers", "16"]
                    if a.cond == "knn":
                        cmd += ["--k", str(a.k), "--retriever", a.retriever]
                    if n:
                        cmd += ["--pool-n", str(n), "--pool-draw", str(a.pool_draw)]
                    out = subprocess.run(cmd, capture_output=True, text=True)
                    last = (out.stdout.strip().splitlines() or [""])[-1]
                    print(f"[n{n or 'all'} r{r} {side} fold{f}] {last}", flush=True)
                    if out.returncode != 0:
                        print(out.stderr[-3000:], flush=True)
                        sys.exit(f"FAILED n{n} r{r} {side} fold{f}")
    print(f"DONE; total non-dev spend ${spent():.2f}")


if __name__ == "__main__":
    main()
