"""Check that recomputed embeddings retrieve the same few-shot examples as the GPT-6.1 runs.

Recomputes, for every test segment of the 5 folds (full retrieval pool, k = 8), the statistics stored in
results/phase2_curve_all.json -> <side>.shots_by_pool_size_r0.all:
  any_shot_has_consensus          at least one of the 8 examples carries one of the segment's consensus codes
  shot_majority_equals_consensus  the most frequent code among the 8 examples is a consensus code
(answer_appears_in_shots needs the GPT answers and is not recomputed.)
Several plausible counting rules are printed for the majority statistic; the original script was not kept.

  python tools/check_retrieval.py
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ft"))
import sft_data as S                # noqa: E402
from retrieval import EmbRetriever  # noqa: E402

ref = json.load(open("results/phase2_curve_all.json"))
for side in ("child", "parent"):
    units = S.load_units(side)
    n = any_hit = 0
    maj = Counter()
    sims = []
    for f in range(5):
        test, train, _ = S.split_units(units, f"fold:{f}")
        r = EmbRetriever(train, "qwen3-emb-0.6b", side)
        for u in test:
            shots = r.topk(u, 8)
            g = set(u["gold"])
            n += 1
            any_hit += any(g & set(s["gold"]) for s in shots)
            c_first = Counter(s["gold"][0] for s in shots)
            c_all = Counter(c for s in shots for c in s["gold"])
            maj["first-code, ties by rank"] += c_first.most_common(1)[0][0] in g
            maj["all-codes, ties by rank"] += c_all.most_common(1)[0][0] in g
            maj["first-code, any tied top"] += any(c in g for c, k in c_first.items() if k == max(c_first.values()))
    want = ref[side]["shots_by_pool_size_r0"]["all"]
    print(f"{side}: n={n}")
    print(f"  any_shot_has_consensus  rebuilt {any_hit}/{n} = {any_hit / n:.6f}   GPT runs {want['any_shot_has_consensus']:.6f}"
          f"  ({round(want['any_shot_has_consensus'] * n)}/{n})")
    for k, v in maj.items():
        print(f"  majority [{k}]  rebuilt {v}/{n} = {v / n:.6f}   GPT runs {want['shot_majority_equals_consensus']:.6f}"
              f"  ({round(want['shot_majority_equals_consensus'] * n)}/{n})")
