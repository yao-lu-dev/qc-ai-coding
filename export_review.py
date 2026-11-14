"""Study 2 · blind-review materials from the Level A disagreements between GPT-6.1 zero-shot and consensus coding.

Pool rule (written before any review): AI answer = majority of the 3 zero-shot runs (gpt-6.1-sol, medium,
codebook V1, frozen prompt); a 3-way split takes run 0. A segment enters the pool when that answer is not one of
the consensus codes. All 18 test families, both sides.

Blinding: the two codes are shown as Code A / Code B in the same format (section + code name + V1 definition);
which one is the AI's is randomised (exactly half per side) and kept only in the answer key. Items are shuffled.
Speaker labels are normalised to Interviewer / Child / Parent (family IDs and timestamps removed).
Segments whose consensus has 2 codes are left out of the blind set (a two-code option would reveal the human
side, since the AI always gives one code); they are listed in the key.

Outputs contain transcript text -> data/exports/ (git-ignored):
  Study2_blind_review_items_v1.xlsx   for reviewers
  Study2_answer_key_v1.xlsx           NOT for reviewers

  python export_review.py
"""
import json, math, re
from collections import Counter
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from summarize import load_run

SEED = 20261114
OUT = "data/exports"
FONT = "Arial"
CHOICES = ["A fits better", "B fits better", "Both fit equally well", "Neither fits"]
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")
HEAD_FILL = PatternFill("solid", fgColor="D9E1F2")
THIN = Border(bottom=Side(style="thin", color="BFBFBF"))
INTERVIEWER = {"interviewer", "nterviewer", "terviewer", "interviwer", "interview"}
LABEL = re.compile(r"^(\s*)([A-Za-z0-9 ]{1,15}?)\s*(\[[^\]]*\])?\s*:\s?")


def clean_labels(text, side):
    if not text:
        return text
    text = re.sub(r"\s*\[\d{1,2}:\d{2}(?::\d{2})?\]", "", text)  # timestamps anywhere

    def who(m):
        lab = m.group(1).lower()
        return {"c": "Child", "p": "Parent"}.get(lab[-1], "Child" if side == "child" else "Parent") + ":"
    text = re.sub(r"(?<![A-Za-z0-9])(F\d{3}[CP]?|\d{3}[CP]|Participant)\s*[:：]", who, text)  # IDs mid-line too
    # IDs used inside a sentence (de-identification artefact, e.g. "attract F014Cs") -> generic word
    text = re.sub(r"(?<![A-Za-z0-9])F\d{3}([CP])s\b",
                  lambda m: "[children]" if m.group(1) == "C" else "[parents]", text)
    # remaining ID tokens are speaker labels without a colon ("F001C Yeah", "F001CAll") -> label
    text = re.sub(r"(?<![A-Za-z0-9])(F\d{3}[CP])(?![a-z])\s*", lambda m: who(m) + " ", text)
    text = re.sub(r"(?<![A-Za-z])(?:Interviewer|nterviewer|terviewer|Interviwer)\s*[:：]", "Interviewer:", text,
                  flags=re.I)
    out = []
    for line in text.splitlines():
        m = LABEL.match(line)
        if m:
            lab = m.group(2).strip().lower()
            if lab in INTERVIEWER:
                line = "Interviewer: " + line[m.end():]
            elif re.fullmatch(r"f?\d{3}[cp]?", lab) or lab == "participant":
                who = {"c": "Child", "p": "Parent"}.get(lab[-1], "Child" if side == "child" else "Parent")
                line = f"{who}: " + line[m.end():]
        out.append(line)
    return "\n".join(out).strip()


def code_info(side):
    cb = json.load(open("codebook_v1.json"))[side]
    info = {}
    for c in cb:
        sec = c["category"].strip()
        bare = re.sub(r"^[0-9]+\.\s*", "", sec).strip()
        label = sec if c["name"].strip().lower() == bare.lower() else f"{c['name']}  ({sec})"
        info[c["id"]] = dict(label=label, section=sec, name=c["name"], definition=c["definition"],
                             emerging=bool(c["added_in_v1"]))
    return info, cb


def ai_answer(R, uid):
    preds = [R[r][uid]["pred"] for r in range(3)]
    top, n = Counter(preds).most_common(1)[0]
    return (top if n >= 2 else preds[0]), preds


def build_pool(side, rng):
    U = {json.loads(l)["uid"]: json.loads(l) for l in open(f"data/segments_{side}.jsonl")}
    R = [{x["uid"]: x for x in load_run(side, range(5), "zs", "gpt-6.1-sol", "medium", r)} for r in range(3)]
    info, _ = code_info(side)
    rows = []
    for uid in R[0]:
        u = U[uid]
        ai, preds = ai_answer(R, uid)
        if ai in u["gold"]:
            continue
        rows.append(dict(uid=uid, u=u, ai=ai, preds=preds, gold=list(u["gold"]),
                         blind=len(u["gold"]) == 1))
    blind = [r for r in rows if r["blind"]]
    order = rng.permutation(len(blind))
    flags = np.array([True] * (len(blind) // 2) + [False] * (len(blind) - len(blind) // 2))
    rng.shuffle(flags)
    pre = "C" if side == "child" else "P"
    for k, i in enumerate(order):
        r = blind[i]
        r["item"] = f"{pre}{k + 1:03d}"
        r["ai_is_A"] = bool(flags[k])
    blind_sorted = [blind[i] for i in order]
    return rows, blind_sorted, info


def est_height(texts_widths):
    lines = 1
    for text, width in texts_widths:
        t = text or ""
        n = sum(max(1, math.ceil(len(p) / max(1, width * 1.05))) for p in t.split("\n"))
        lines = max(lines, n)
    return min(409, 13.5 * lines + 4)


def style_header(ws, ncol, height=30):
    for c in range(1, ncol + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = Font(name=FONT, bold=True, size=10)
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[1].height = height
    ws.freeze_panes = "B2"


ITEM_COLS = [("Item ID", 9), ("Interviewer's preceding question", 38), ("Interview passage", 70),
             ("Code A", 28), ("Code A definition", 42), ("Code B", 28), ("Code B definition", 42),
             ("Your judgment\n(choose from list)", 22), ("If neither fits: the code you would use (optional)", 28),
             ("Comments (optional)", 30)]


def items_sheet(wb, title, blind, info, side):
    ws = wb.create_sheet(title)
    for j, (h, w) in enumerate(ITEM_COLS, 1):
        ws.cell(row=1, column=j, value=h)
        ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = w
    style_header(ws, len(ITEM_COLS), 42)
    dv = DataValidation(type="list", formula1='"' + ",".join(CHOICES) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Please choose from the list",
                        error="Choose one of: " + "; ".join(CHOICES))
    ws.add_data_validation(dv)
    for i, r in enumerate(blind, 2):
        a, b = (r["ai"], r["gold"][0]) if r["ai_is_A"] else (r["gold"][0], r["ai"])
        q = clean_labels(r["u"].get("context_q") or "", side)
        vals = [r["item"], q, clean_labels(r["u"]["text"], side), info[a]["label"], info[a]["definition"],
                info[b]["label"], info[b]["definition"], None, None, None]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=10)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = THIN
            if j >= 8:
                c.fill = INPUT_FILL
        ws.row_dimensions[i].height = est_height([(vals[1], 38), (vals[2], 70), (vals[4], 42), (vals[6], 42)])
    dv.add(f"H2:H{len(blind) + 1}")
    ws.auto_filter.ref = f"A1:J{len(blind) + 1}"
    return ws


def codebook_sheet(wb, title, side):
    info, cb = code_info(side)
    ex = json.load(open(f"data/codebook_examples_{side}.json"))
    ws = wb.create_sheet(title)
    cols = [("Section", 30), ("Code", 34), ("Definition", 60), ("Example(s) from the codebook", 80)]
    for j, (h, w) in enumerate(cols, 1):
        ws.cell(row=1, column=j, value=h)
        ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = w
    style_header(ws, len(cols))
    for i, c in enumerate(cb, 2):
        vals = [c["category"], c["name"], c["definition"], "\n".join(ex.get(c["id"], []))]
        for j, v in enumerate(vals, 1):
            cell = ws.cell(row=i, column=j, value=v)
            cell.font = Font(name=FONT, size=10)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = THIN
        ws.row_dimensions[i].height = est_height([(vals[2], 60), (vals[3], 80)])


def instructions_sheet(wb, n_child, n_parent):
    ws = wb.active
    ws.title = "Instructions"
    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 110
    rows = [
        ("Blind review of interview coding", None),
        ("What this is", "Each row shows a passage from a parent or child interview and two candidate codes from the "
                         "study codebook, labelled Code A and Code B. The two codes come from two different coding "
                         "processes. You are not told which code came from which process, and the order is random."),
        ("Your task", "Decide which code fits the passage better according to the codebook definitions. "
                      "Judge only how well each code fits the passage and the codebook; do not try to guess where a "
                      "code came from."),
        ("What to fill in", "Only the yellow columns. Column H (required): choose one option from the drop-down list: "
                            + " / ".join(CHOICES) + ". Column I (optional): if neither code fits, the code you would "
                            "use. Column J (optional): any comment, e.g. why the decision was difficult."),
        ("Context shown", "\"Interviewer's preceding question\" is the last question the interviewer asked before the "
                          "passage. It is blank when the passage itself begins with the interviewer's question."),
        ("Codebook", "The sheets \"Codebook - child\" and \"Codebook - parent\" list every code with its definition "
                     "and the examples given in the codebook. Use the child codebook for the child items and the "
                     "parent codebook for the parent items."),
        ("Items", f"Sheet \"Child items\": {n_child} passages (child interviews). Sheet \"Parent items\": "
                  f"{n_parent} passages (parent interviews)."),
        ("Example (format only)", "Item C000 | Question: \"If there's any challenges that you are facing right now in "
                                  "your family, what do you usually do to cope with that?\" | Passage: \"Child: right "
                                  "now I'm journaling, that helps. Also distracting myself with a book in my room\" | "
                                  "Code A: Coping strategies (6. Current family experience) | Code B: Coping "
                                  "strategies (9. Child mental health) | Your judgment: A fits better | Comment: The "
                                  "question is about challenges in the family."),
        ("Confidential", "This file contains interview data from a research study. Do not copy, forward, or share it, "
                         "and delete it when the review is finished."),
    ]
    for i, (k, v) in enumerate(rows, 1):
        a = ws.cell(row=i, column=1, value=k)
        a.font = Font(name=FONT, bold=True, size=12 if i == 1 else 10)
        a.alignment = Alignment(vertical="top", wrap_text=True)
        if v:
            b = ws.cell(row=i, column=2, value=v)
            b.font = Font(name=FONT, size=10)
            b.alignment = Alignment(wrap_text=True, vertical="top")
            ws.row_dimensions[i].height = est_height([(v, 110)])
    ws.cell(row=4, column=2).fill = INPUT_FILL


def key_workbook(pools, path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Key"
    head = ["Item ID", "Side", "In blind set", "Not in blind set because", "AI shown as", "AI code ID", "AI code",
            "AI code section", "Consensus code ID(s)", "Consensus code(s)", "Consensus section", "Same section",
            "AI run 1", "AI run 2", "AI run 3", "Runs giving the AI answer", "AI code is emerging (V1)",
            "Consensus code is emerging (V1)", "Transcript", "Family", "Human coder group", "Segment UID"]
    ws.append(head)
    for side, (rows, blind, info) in pools.items():
        ordered = blind + [r for r in rows if not r["blind"]]
        for r in ordered:
            g = r["gold"]
            ws.append([r.get("item", "-"), side, "Yes" if r["blind"] else "No",
                       "" if r["blind"] else "consensus has 2 codes",
                       ("A" if r["ai_is_A"] else "B") if r["blind"] else "-",
                       r["ai"], info[r["ai"]]["label"], info[r["ai"]]["section"],
                       "; ".join(g), "; ".join(info[x]["label"] for x in g), info[g[0]]["section"],
                       "Yes" if info[r["ai"]]["section"] == info[g[0]]["section"] else "No",
                       *r["preds"], sum(p == r["ai"] for p in r["preds"]),
                       "Yes" if info[r["ai"]]["emerging"] else "No",
                       "Yes" if any(info[x]["emerging"] for x in g) else "No",
                       r["u"]["doc"], r["u"]["family"], r["u"]["coder"], r["uid"]])
    widths = [9, 7, 9, 20, 9, 9, 40, 30, 12, 40, 30, 9, 9, 9, 9, 10, 10, 10, 11, 8, 12, 12]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = w
    for row in ws.iter_rows():
        for c in row:
            c.font = Font(name=FONT, size=10, bold=c.row == 1)
            c.alignment = Alignment(wrap_text=c.row == 1, vertical="top")
    style_header(ws, len(head), 42)
    ws.auto_filter.ref = f"A1:V{ws.max_row}"
    n = ws.max_row

    sm = wb.create_sheet("Summary")
    sm.append(["", "child", "parent", "Total"])
    def f(side_col, cond):
        return f'=COUNTIFS(Key!$B$2:$B${n},{side_col}$1{cond})'
    lines = [("Disagreements (AI majority answer not a consensus code)", ""),
             ("In blind set", ',Key!$C$2:$C$' + str(n) + ',"Yes"'),
             ("Left out (consensus has 2 codes)", ',Key!$C$2:$C$' + str(n) + ',"No"'),
             ("AI shown as Code A", ',Key!$E$2:$E$' + str(n) + ',"A"'),
             ("AI shown as Code B", ',Key!$E$2:$E$' + str(n) + ',"B"'),
             ("Blind items: AI and consensus codes in the same section",
              ',Key!$C$2:$C$' + str(n) + ',"Yes",Key!$L$2:$L$' + str(n) + ',"Yes"'),
             ("Blind items: different sections",
              ',Key!$C$2:$C$' + str(n) + ',"Yes",Key!$L$2:$L$' + str(n) + ',"No"'),
             ("Blind items: all 3 AI runs gave the same answer",
              ',Key!$C$2:$C$' + str(n) + ',"Yes",Key!$P$2:$P$' + str(n) + ',3')]
    for i, (lab, cond) in enumerate(lines, 2):
        sm.cell(row=i, column=1, value=lab)
        sm.cell(row=i, column=2, value=f("B", cond))
        sm.cell(row=i, column=3, value=f("C", cond))
        sm.cell(row=i, column=4, value=f"=B{i}+C{i}")
    sm.column_dimensions["A"].width = 58
    for row in sm.iter_rows():
        for c in row:
            c.font = Font(name=FONT, size=10, bold=c.row == 1 or c.column == 1 and False)
    for c in sm[1]:
        c.fill = HEAD_FILL
        c.font = Font(name=FONT, size=10, bold=True)

    nt = wb.create_sheet("Notes")
    notes = [
        "ANSWER KEY - do not share with reviewers.",
        "AI coder: GPT-6.1 Sol (gpt-6.1-sol), reasoning effort medium, codebook V1 only (zero-shot), frozen prompt "
        "levelA-v1-frozen-2026-11-10; 3 runs per segment. AI answer = majority of the 3 runs (a 3-way split takes run 1).",
        "Pool: every Level A test segment (18 families, 5-fold test sets) where the AI answer is not one of the "
        "consensus codes.",
        "Blind set: pool minus segments whose consensus has 2 codes (a two-code option would reveal the human side).",
        "Code A / Code B: AI side randomised with exactly half per interview type; items shuffled. Random seed "
        f"{SEED}. Speaker labels normalised to Interviewer / Child / Parent; family IDs and timestamps removed from the "
        "passages shown to reviewers.",
        "Reviewers see: interviewer's preceding question (same context the AI saw), the passage, both codes with section "
        "and V1 definition, and the full V1 codebook (definitions + examples).",
        "Columns: 'Human coder group' = MAXQDA document group of the consensus coding; 'Same section' compares the AI "
        "code's section with the first consensus code's section.",
        "Generated by export_review.py (GitHub srumasterx/qc-ai-coding). Contains interview text: keep within the team.",
    ]
    nt.column_dimensions["A"].width = 130
    for i, t in enumerate(notes, 1):
        c = nt.cell(row=i, column=1, value=t)
        c.font = Font(name=FONT, size=10, bold=i == 1)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def main():
    rng = np.random.default_rng(SEED)
    pools = {side: build_pool(side, rng) for side in ("child", "parent")}
    wb = Workbook()
    instructions_sheet(wb, len(pools["child"][1]), len(pools["parent"][1]))
    items_sheet(wb, "Child items", pools["child"][1], pools["child"][2], "child")
    items_sheet(wb, "Parent items", pools["parent"][1], pools["parent"][2], "parent")
    codebook_sheet(wb, "Codebook - child", "child")
    codebook_sheet(wb, "Codebook - parent", "parent")
    p1 = f"{OUT}/Study2_blind_review_items_v1.xlsx"
    wb.save(p1)
    p2 = f"{OUT}/Study2_answer_key_v1.xlsx"
    key_workbook(pools, p2)
    for side, (rows, blind, _) in pools.items():
        print(side, "pool", len(rows), "blind", len(blind), "AI as A", sum(r["ai_is_A"] for r in blind))
    print(p1, p2)


if __name__ == "__main__":
    main()
