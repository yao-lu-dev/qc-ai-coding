"""Figures for the README, drawn as plain SVG from the summary files in results/.

  python tools/make_readme_figures.py      # -> docs/figures/agreement_by_approach.svg, data_efficiency.svg

Static images (no hover layer); value and direct labels stand in for a table view. Colors: reference
categorical slots 1-2 (blue, orange) for the two AI families, neutral gray for the non-LLM baseline and for
reference lines; text always in text inks.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
SURFACE, BORDER, GRID = "#ffffff", "#e3e3e3", "#ececec"
TEXT1, TEXT2 = "#191919", "#666666"
BLUE, ORANGE, GRAY, GRAY_REF = "#257de0", "#f47230", "#a3a3a3", "#8a8a8a"


def load(name):
    return json.load(open(os.path.join(ROOT, "results", name)))


def agreement_rows():
    gpt = {(r["side"], r["cond"]): r["agreement"] for r in load("phase1_gpt_v1_18fam.json")}
    qwen = {(r["side"], r["cond"]): r["agreement"] for r in load("phase3_qwen_prompting_18fam.json")}
    base = {(r["side"], r["cond"]): r["agreement"] for r in load("phase2_baseline_18fam.json")}
    fs = "knn-k8-qwen3-emb-0.6b"
    return [  # label, family color, child, parent
        ("GPT-6.1 + retrieved examples", BLUE, gpt[("child", fs)], gpt[("parent", fs)]),
        ("GPT-6.1, codebook only", BLUE, gpt[("child", "zs")], gpt[("parent", "zs")]),
        ("Qwen3.8-27B + retrieved examples", ORANGE, qwen[("child", fs)], qwen[("parent", fs)]),
        ("Qwen3.8-27B, codebook only", ORANGE, qwen[("child", "zs")], qwen[("parent", "zs")]),
        ("Embeddings + classifier", GRAY, base[("child", "sup-qwen3-emb-0.6b")], base[("parent", "sup-qwen3-emb-0.6b")]),
        ("Word counts + classifier", GRAY, base[("child", "sup-tfidf")], base[("parent", "sup-tfidf")]),
    ]


def svg_open(w, h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{FONT}" role="img">',
            f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="10" fill="{SURFACE}" stroke="{BORDER}"/>']


def text(x, y, s, size=12, fill=TEXT1, anchor="start", weight="normal"):
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def bar(x0, y, w, h, color):
    """horizontal bar from the baseline x0; 4px rounding on the data end only"""
    r = min(4, w / 2, h / 2)
    return (f'<path d="M{x0:.1f},{y:.1f} H{x0 + w - r:.1f} Q{x0 + w:.1f},{y:.1f} {x0 + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x0 + w:.1f},{y + h:.1f} {x0 + w - r:.1f},{y + h:.1f} H{x0:.1f} Z" fill="{color}"/>')


def fig_agreement():
    rows = agreement_rows()
    W, H = 900, 400
    label_w, top, row_h, bar_h = 250, 108, 38, 14
    panel_w, gap = 270, 60
    xmax = 0.8
    out = svg_open(W, H)
    out.append(text(24, 34, "Agreement with the research team's consensus codes", 17, weight="600"))
    out.append(text(24, 56, "Share of interview segments where the method chose a consensus code. "
                            "18 test families never used for development.", 12, TEXT2))
    # legend
    lx = 24
    for lab, col in [("Frontier AI model (GPT-6.1)", BLUE), ("Open-weight AI model, runs locally (Qwen3.8-27B)", ORANGE),
                     ("No large language model (classic machine learning)", GRAY)]:
        out.append(f'<rect x="{lx}" y="70" width="12" height="12" rx="3" fill="{col}"/>')
        out.append(text(lx + 18, 80.5, lab, 12, TEXT1))
        lx += 18 + len(lab) * 6.4 + 22
    for p, (side, n) in enumerate([("Child interviews", 937), ("Parent interviews", 1391)]):
        x0 = label_w + 24 + p * (panel_w + gap)
        out.append(text(x0, top - 8, f"{side} ({n:,} segments)", 12.5, TEXT1, weight="600"))
        for t in (0, 0.2, 0.4, 0.6, 0.8):
            gx = x0 + panel_w * t / xmax
            out.append(f'<line x1="{gx:.1f}" y1="{top}" x2="{gx:.1f}" y2="{top + row_h * len(rows)}" stroke="{GRID}"/>')
            out.append(text(gx, top + row_h * len(rows) + 16, f"{int(t * 100)}%", 11, TEXT2, "middle"))
        out.append(f'<line x1="{x0}" y1="{top}" x2="{x0}" y2="{top + row_h * len(rows)}" stroke="#bdbdbd"/>')
        for i, (lab, col, c, pa) in enumerate(rows):
            v = c if p == 0 else pa
            y = top + i * row_h + (row_h - bar_h) / 2
            w = panel_w * v / xmax
            out.append(bar(x0, y, w, bar_h, col))
            out.append(text(x0 + w + 6, y + bar_h - 2.5, f"{v * 100:.1f}%", 12, TEXT1))
    for i, (lab, *_rest) in enumerate(rows):
        out.append(text(label_w + 12, top + i * row_h + row_h / 2 + 4.5, lab, 12.5, TEXT1, "end"))
    out.append(text(24, H - 18, "Retrieved examples = each segment is shown together with the 8 most similar segments "
                                "already coded by the team in other families. Source: results/*_18fam.json", 11, TEXT2))
    out.append("</svg>")
    return "\n".join(out)


def fig_efficiency():
    d = load("phase2_curve_all.json")
    keys = ["2", "4", "8", "16", "all"]
    W, H = 900, 430
    top, ph, pw, left, gap = 130, 220, 330, 70, 110
    ymin, ymax = 0.3, 0.8
    out = svg_open(W, H)
    out.append(text(24, 34, "How many interviews must be hand-coded first?", 17, weight="600"))
    out.append(text(24, 56, "Agreement as the pool of already-coded families grows (same families for both methods). "
                            "Dashed line: AI with the codebook only, no coded examples.", 12, TEXT2))
    for p, side in enumerate(["child", "parent"]):
        c = d[side]
        fs = [c["points"][k]["few_shot_r0"]["agreement"] for k in keys]
        emb = [c["points"][k]["sup-qwen3-emb-0.6b_draw0"]["agreement"] if k != "all"
               else c["points"][k]["sup-qwen3-emb-0.6b"]["agreement"] for k in keys]
        zs = c["zero_shot_mean3"]["agreement"]
        x0 = left + p * (pw + gap)
        X = lambda i: x0 + 10 + i * (pw - 20) / (len(keys) - 1)
        Y = lambda v: top + ph * (ymax - v) / (ymax - ymin)
        out.append(text(x0, top - 16, f"{side.capitalize()} interviews", 12.5, TEXT1, weight="600"))
        for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            out.append(f'<line x1="{x0}" y1="{Y(t):.1f}" x2="{x0 + pw}" y2="{Y(t):.1f}" stroke="{GRID}"/>')
            out.append(text(x0 - 8, Y(t) + 4, f"{int(t * 100)}%", 11, TEXT2, "end"))
        for i, k in enumerate(keys):
            out.append(text(X(i), top + ph + 18, "all (18–19)" if k == "all" else k, 11, TEXT2, "middle"))
        out.append(text(x0 + pw / 2, top + ph + 36, "hand-coded families available", 11, TEXT2, "middle"))
        out.append(f'<line x1="{x0}" y1="{Y(zs):.1f}" x2="{x0 + pw}" y2="{Y(zs):.1f}" stroke="{GRAY_REF}" '
                   f'stroke-width="1.5" stroke-dasharray="5 4"/>')
        for vals, col in [(emb, GRAY), (fs, BLUE)]:
            pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
            out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round"/>')
            for i, v in enumerate(vals):
                out.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{col}" stroke="{SURFACE}" stroke-width="2"/>')
        # selective labels: first and last point of each line
        out.append(text(X(0), Y(fs[0]) - 10, f"{fs[0] * 100:.0f}%", 11.5, TEXT1, "middle"))
        out.append(text(X(0), Y(emb[0]) + 20, f"{emb[0] * 100:.0f}%", 11.5, TEXT1, "middle"))
        out.append(text(X(4), Y(emb[4]) + 20, f"{emb[4] * 100:.0f}%", 11.5, TEXT1, "middle"))
    # legend (one row, under the title)
    lx = 24
    for lab, col, dash in [("GPT-6.1 + retrieved examples", BLUE, False), ("Embeddings + classifier (no LLM)", GRAY, False),
                           ("GPT-6.1, codebook only", GRAY_REF, True)]:
        if dash:
            out.append(f'<line x1="{lx}" y1="76" x2="{lx + 18}" y2="76" stroke="{col}" stroke-width="1.5" stroke-dasharray="5 4"/>')
        else:
            out.append(f'<line x1="{lx}" y1="76" x2="{lx + 18}" y2="76" stroke="{col}" stroke-width="2"/>'
                       f'<circle cx="{lx + 9}" cy="76" r="4" fill="{col}"/>')
        out.append(text(lx + 24, 80.5, lab, 12, TEXT1))
        lx += 24 + len(lab) * 6.4 + 26
    out.append(text(24, H - 16, "One family = one child and one parent interview. Source: results/phase2_curve_all.json",
                    11, TEXT2))
    out.append("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, fn in [("agreement_by_approach.svg", fig_agreement), ("data_efficiency.svg", fig_efficiency)]:
        open(os.path.join(OUT, name), "w").write(fn())
        print("wrote", os.path.join("docs", "figures", name))
