"""Export, for every few-shot test segment, the 8 retrieved examples that went into its prompt,
plus both conditions' answers. Output contains transcript text -> data/exports/ (git-ignored).

  python export_shots.py --folds 0 3 4 --out data/exports/few_shot_examples_10families_v0.xlsx
"""
import argparse, json
from collections import Counter
import numpy as np
import pandas as pd
import codebook as cb

K = "knn-k8-qwen3-emb-0.6b"
M = "gpt-6.1-sol__medium"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T, S = [], []
    for side in ("child", "parent"):
        U = {json.loads(l)["uid"]: json.loads(l) for l in open(f"data/segments_{side}.jsonl")}
        ct = cb.code_table(side)
        nm = lambda c: f"{c} {ct[c]['name']}" if c in ct else str(c)
        z = np.load(f"data/emb/qwen3-emb-0.6b_{side}.npz")
        idx = {u: i for i, u in enumerate(z["uids"])}
        X = z["X"]
        for f in a.folds:
            ZS = [{json.loads(l)["uid"]: json.loads(l)["pred"] for l in open(f"runs/{side}__fold{f}__zs__{M}__r{r}.jsonl")} for r in (0, 1, 2)]
            KN = [{json.loads(l)["uid"]: json.loads(l) for l in open(f"runs/{side}__fold{f}__{K}__{M}__r{r}.jsonl")} for r in (0, 1, 2)]
            for uid, row in KN[0].items():
                u = U[uid]
                shots = [U[s] for s in row["shots"]]
                flat = [c for s in shots for c in s["gold"]]
                T.append({"侧": side, "fold": f, "segment ID": uid, "transcript": u["doc"], "人工编码者": u["coder"],
                          "前置访谈者提问": u.get("context_q") or "", "segment 原文": u["text"],
                          "人工共识码": "; ".join(nm(c) for c in u["gold"]),
                          **{f"zero-shot r{r}": nm(ZS[r][uid]) for r in range(3)},
                          "zero-shot 3遍中与人工一致": sum(ZS[r][uid] in u["gold"] for r in range(3)),
                          **{f"few-shot r{r}": nm(KN[r][uid]["pred"]) for r in range(3)},
                          "few-shot 3遍中与人工一致": sum(KN[r][uid]["pred"] in u["gold"] for r in range(3)),
                          "8个示例中带人工共识码的个数": sum(any(g in s["gold"] for g in u["gold"]) for s in shots),
                          "8个示例的多数码": nm(Counter(flat).most_common(1)[0][0])})
                for i, s in enumerate(shots, 1):
                    S.append({"侧": side, "fold": f, "目标 segment ID": uid, "目标 transcript": u["doc"], "示例排名": i,
                              "相似度(cosine)": round(float(X[idx[s["uid"]]] @ X[idx[uid]]), 4),
                              "示例 segment ID": s["uid"], "示例 transcript": s["doc"], "示例的人工编码者": s["coder"],
                              "示例的人工共识码": "; ".join(nm(c) for c in s["gold"]),
                              "示例的前置提问": s.get("context_q") or "", "示例 segment 原文": s["text"]})
    readme = pd.DataFrame({"说明": [
        "Phase 1 · GPT few-shot(condition 2)每条 test segment 实际放进 prompt 的 8 个示例,以及两种条件 3 遍的回答。codebook V1(2026-11-02 定稿),gpt-6.1-sol,reasoning effort medium。",
        f"范围:fold {' / '.join(map(str, a.folds))};child 和 parent 两侧。",
        "检索:Qwen3-Embedding-0.6B 把 [前置提问 + segment] 编成向量,用余弦相似度从'该 fold 以外所有家庭、同一侧'的已编码 segment 中取最相似的 8 条;排名 1 = 最相似。3 遍运行用的示例完全相同,只有模型的回答可能不同。",
        "示例在 prompt 里的格式:前置提问(如有)+ segment 原文 + 'Code(s) assigned by the research team: [码号] 码名';8 条示例之后是要编码的 segment。",
        "工作表 targets:每条 test segment 一行。工作表 shots:每条 test segment × 8 个示例,一行一个示例。",
        "注意:含 transcript 原文,仅限团队内部使用,不要上传到 GitHub。"]})
    with pd.ExcelWriter(a.out, engine="openpyxl") as w:
        readme.to_excel(w, sheet_name="说明", index=False)
        pd.DataFrame(T).to_excel(w, sheet_name="targets", index=False)
        pd.DataFrame(S).to_excel(w, sheet_name="shots", index=False)
        w.sheets["说明"].column_dimensions["A"].width = 140
        for name, widths in (("targets", {"F": 50, "G": 80, "H": 40}), ("shots", {"J": 40, "K": 50, "L": 80})):
            for col, wd in widths.items():
                w.sheets[name].column_dimensions[col].width = wd
            w.sheets[name].freeze_panes = "A2"
    print(a.out, len(T), "targets,", len(S), "shot rows")


if __name__ == "__main__":
    main()
