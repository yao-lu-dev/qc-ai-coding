"""Build Codebook V1 (child + parent) from the original docx files.

Yellow highlight  = correction to the original text (original wording in a Word comment)
Green highlight   = code used in MAXQDA coding but missing from the codebook (new table at the end)
"""
import copy, json, sys
from collections import Counter
import docx
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml.ns import qn

sys.path.insert(0, "/home/claude/qc-ai-coding")
import codebook as cb

AUTHOR, INITIALS = "Yao Lu", "YL"
YEL, GRN = WD_COLOR_INDEX.YELLOW, WD_COLOR_INDEX.BRIGHT_GREEN
DATA = "/home/claude/qc-ai-coding/data"


# ------------------------------------------------------------------ helpers
def find_row(table, cat_prefix, sub_pred):
    hits = [r for r in table.rows
            if r.cells[0].text.strip().startswith(cat_prefix) and sub_pred(r.cells[1].text.strip())]
    assert len(hits) == 1, (cat_prefix, len(hits), [h.cells[1].text for h in hits])
    return hits[0]


def replace_in_cell(doc, cell, old, new, comment, color=YEL):
    """Replace the first occurrence of `old` in the cell with `new`, highlight it, attach a comment."""
    for p in cell.paragraphs:
        full = "".join(r.text for r in p.runs)
        i = full.find(old)
        if i < 0:
            continue
        # merge all runs that the match touches into the first touched run
        pos, touched = 0, []
        for r in p.runs:
            a, b = pos, pos + len(r.text)
            if b > i and a < i + len(old):
                touched.append((r, a))
            pos = b
        first, a0 = touched[0]
        if len(touched) > 1:
            first.text = "".join(r.text for r, _ in touched)
            for r, _ in touched[1:]:
                r._r.getparent().remove(r._r)
        t = first.text
        s = i - a0
        before, after = t[:s], t[s + len(old):]
        r_el = first._r
        mid_el, aft_el = copy.deepcopy(r_el), copy.deepcopy(r_el)
        r_el.addnext(mid_el)
        mid_el.addnext(aft_el)
        first.text = before
        mid = docx.text.run.Run(mid_el, first._parent)
        aft = docx.text.run.Run(aft_el, first._parent)
        mid.text, aft.text = new, after
        mid.font.highlight_color = color
        if not before:
            r_el.getparent().remove(r_el)
        if not after:
            aft_el.getparent().remove(aft_el)
        doc.add_comment(mid, text=comment, author=AUTHOR, initials=INITIALS)
        return mid
    raise ValueError(f"not found: {old!r} in {cell.text[:80]!r}")


def fill_empty_cell(doc, cell, template_run, text, comment, color=YEL):
    p = cell.paragraphs[0]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    el = copy.deepcopy(template_run._r)
    p._p.append(el)
    run = docx.text.run.Run(el, p)
    run.text = text
    run.font.highlight_color = color
    doc.add_comment(run, text=comment, author=AUTHOR, initials=INITIALS)
    return run


def comment_on(doc, cell, comment):
    runs = [r for p in cell.paragraphs for r in p.runs if r.text.strip()]
    doc.add_comment(runs[0], text=comment, author=AUTHOR, initials=INITIALS)


def add_legend(doc, extra=None):
    """Insert the V1 legend between the 'Note:' line and the main table."""
    tbl = doc.tables[0]._tbl
    lines = [
        [("Version 1 (V1), 19 October 2026, prepared for review by the coding team.", None)],
        [("Yellow highlight", YEL), (": corrections to the original text. The original wording is given in a comment.", None)],
        [("Green highlight", GRN), (": codes that were used in the MAXQDA coding but were not in this codebook, added in a new table at the end. "
                                    "Their definitions are drafts written from the code names and the coded segments; please confirm or revise them.", None)],
    ]
    if extra:
        lines.append([(extra, None)])
    for parts in lines:
        p_el = docx.oxml.parse_xml('<w:p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>')
        tbl.addprevious(p_el)
        p = docx.text.paragraph.Paragraph(p_el, doc._body)
        for text, color in parts:
            r = p.add_run(text)
            r.font.name = "Times New Roman"
            r.font.size = docx.shared.Pt(12)
            if color is not None:
                r.font.highlight_color = color
                r.bold = True
    spacer = docx.oxml.parse_xml('<w:p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>')
    tbl.addprevious(spacer)


def append_new_table(doc, orig_table, title, intro, rows):
    h = doc.add_paragraph()
    hr = h.add_run(title)
    hr.bold = True
    hr.font.name = "Times New Roman"
    hr.font.size = docx.shared.Pt(12)
    hr.font.highlight_color = GRN
    h.paragraph_format.space_before = docx.shared.Pt(18)
    ip = doc.add_paragraph()
    ir = ip.add_run(intro)
    ir.font.name = "Times New Roman"
    ir.font.size = docx.shared.Pt(12)
    # new table = copy of the original table with its header row + one template row
    tbl_el = copy.deepcopy(orig_table._tbl)
    trs = tbl_el.findall(qn("w:tr"))
    header, template = trs[0], trs[1]
    for tr in trs[2:]:
        tbl_el.remove(tr)
    tbl_el.remove(template)
    ip._p.addnext(tbl_el)
    new_t = docx.table.Table(tbl_el, ip._parent)
    hdr_texts = ["CODES", "SUBCODES", "DEFINITION (DRAFT)", "MAXQDA CODE AND USE"]
    for cell, txt in zip(new_t.rows[0].cells, hdr_texts):
        _set_cell(cell, txt, highlight=None, bold=True)
    for vals in rows:
        tr = copy.deepcopy(template)
        tbl_el.append(tr)
        row = new_t.rows[-1]
        for cell, txt in zip(row.cells, vals):
            _set_cell(cell, txt, highlight=GRN, bold=False)
    # empty paragraph after the table so the document does not end with a table
    tbl_el.addnext(docx.oxml.parse_xml('<w:p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'))
    return new_t


def _set_cell(cell, text, highlight, bold):
    ps = cell.paragraphs
    for extra in ps[1:]:
        extra._p.getparent().remove(extra._p)
    p = ps[0]
    numpr = p._p.find(".//" + qn("w:numPr"))
    if numpr is not None:
        numpr.getparent().remove(numpr)
    runs = p.runs
    tmpl = copy.deepcopy(runs[0]._r) if runs else None
    for r in runs:
        r._r.getparent().remove(r._r)
    if tmpl is not None:
        for t in tmpl.findall(qn("w:t")):
            tmpl.remove(t)
        p._p.append(tmpl)
        run = docx.text.run.Run(tmpl, p)
    else:
        run = p.add_run()
    run.text = text
    run.bold = bold
    run.font.size = docx.shared.Pt(12)
    run.font.highlight_color = highlight


def usage(side):
    units = [json.loads(l) for l in open(f"{DATA}/segments_{side}.jsonl")]
    out = {}
    for code in cb.code_ids(side):
        segs = [u for u in units if code in u["gold"]]
        mx = Counter(m for u in segs for m in u["maxqda"] if cb.map_code(side, m) == code)
        coders = Counter(u["coder"] for u in segs)
        out[code] = dict(n=len(segs), docs=sorted({u["doc"] for u in segs}), maxqda=mx, coders=coders)
    return out


def use_text(u, extra=""):
    names = "; ".join(f"'{k}'" + (f" ({v})" if len(u["maxqda"]) > 1 else "") for k, v in u["maxqda"].most_common())
    return f"MAXQDA: {names}. Used in {u["n"]} segment{"s" if u["n"] != 1 else ""} across {len(u['docs'])} of 22 transcripts.{extra}"


# ------------------------------------------------------------------ CHILD
def build_child(src, out):
    doc = docx.Document(src)
    t = doc.tables[0]
    U = usage("child")

    # header note: comment only
    note = doc.paragraphs[2]
    doc.add_comment([r for r in note.runs if r.text.strip()][0],
                    text="The note says the codes were developed from three interviews, but only two are listed (F002C and F024C). Please add the third interview or change 'three' to 'two'. Not changed in V1.",
                    author=AUTHOR, initials=INITIALS)

    r = find_row(t, "2.", lambda s: s.startswith("2.5") and "Other support" in s)
    replace_in_cell(doc, r.cells[1], "2.5", "2.5a",
                    "Original: '2.5'. Two subcodes in this section were both numbered 2.5 (Other support; Programs, activities, and workload). Renumbered 2.5a and 2.5b so that every code has a unique number.")
    r = find_row(t, "2.", lambda s: s.startswith("2.5") and "Programs" in s)
    replace_in_cell(doc, r.cells[1], "2.5", "2.5b", "Original: '2.5'. See the comment on 2.5a.")

    r = find_row(t, "6.", lambda s: s.startswith("6.8"))
    replace_in_cell(doc, r.cells[2], "mom", "dad",
                    "Original: 'Moments when the child feels close to mom.' This is the same text as 6.5 (Closeness with mother); 6.8 is Closeness with father.")
    r = find_row(t, "6.", lambda s: s.startswith("6.14"))
    replace_in_cell(doc, r.cells[2], "at elementary school", "in the family",
                    "Original: '...challenges/risks experienced at elementary school' (same text as 2.6). 6.14 is under Current family experience, so 'in the family' appears to be intended.")

    add_legend(doc)
    rows = [
        ("4. Separation experiences", "4.15 Age / duration of separation",
         "The child's age when separated from the biological parents (sent to China) and/or how long the separation lasted.",
         use_text(U["4.15"])),
        ("5. Reunification experiences", "5.3 Positive experiences at reunification",
         "Positive experiences when the child returned to the US and began living with the biological parents (e.g., feeling welcomed, adapting easily).",
         use_text(U["5.3"])),
        ("5. Reunification experiences", "5.4 Negative experiences at reunification",
         "Negative or difficult experiences when the child returned to the US and began living with the biological parents (e.g., missing the caregivers in China, feeling the parents were strangers, strict or harsh treatment).",
         use_text(U["5.4"])),
        ("5. Reunification experiences", "5.5 Coping at reunification",
         "Strategies the child used to cope with challenges after returning to the US and reuniting with the biological parents.",
         use_text(U["5.5"])),
        ("6. Current family experience", "6.17 Interaction focus",
         "What the child's interactions with the parents mainly revolve around (e.g., schoolwork and grades, daily routines, leisure).",
         use_text(U["6.17"], " All coded by Rebecca (F024C-F032C); not used in the 13 transcripts coded by Saige or Iris.")),
        ("6. Current family experience", "6.18 Educational expectations",
         "The parents' expectations for the child's education and academic achievement, as perceived by the child (e.g., grades, college).",
         use_text(U["6.18"], " All coded by Rebecca (F024C-F032C); not used in the 13 transcripts coded by Saige or Iris.")),
        ("14. Parent Evaluation", "--",
         "How the child thinks the parents would describe him or her (e.g., \"How would your parents describe you?\").",
         use_text(U["14"], " All coded by Rebecca (F024C-F032C); not used in the 13 transcripts coded by Saige or Iris.")),
    ]
    for code in ("6.17", "6.18", "14"):
        assert set(U[code]["coders"]) == {"Rebecca"}, (code, U[code]["coders"])
    for sec in doc.sections:
        sec.gutter = docx.shared.Emu(0)  # original lacks w:gutter (schema-required); no visual change
    append_new_table(doc, t,
                     "Codes used in the MAXQDA coding but not in the original codebook (added in V1)",
                     "These 7 codes appear in the consensus coding exported from MAXQDA but have no entry above. The code numbers are proposals that follow the existing sections. Definitions are drafts for the coding team to confirm or revise.",
                     rows)
    doc.save(out)


# ------------------------------------------------------------------ PARENT
def build_parent(src, out):
    doc = docx.Document(src)
    t = doc.tables[0]
    U = usage("parent")

    r = find_row(t, "2.Current family", lambda s: s.startswith("2.5") and "relationship" in s)
    replace_in_cell(doc, r.cells[1], "2.5", "2.5a",
                    "Original: '2.5'. Two subcodes were both numbered 2.5 (Father-child relationship; Father engagement). Renumbered 2.5a and 2.5b.")
    r = find_row(t, "2.Current family", lambda s: s.startswith("2.5") and "engagement" in s)
    replace_in_cell(doc, r.cells[1], "2.5", "2.5b", "Original: '2.5'. See the comment on 2.5a.")
    r = find_row(t, "2.Current family", lambda s: s.startswith("2.9"))
    replace_in_cell(doc, r.cells[1], "2.9.", "2.9", "Original: '2.9.' (extra period).")
    replace_in_cell(doc, r.cells[2], "see if the family", "see in the family",
                    "Original: '...that the parent expects to see if the family'.")
    r = find_row(t, "3. Separation", lambda s: s.startswith("3.7") and "relationship" in s)
    replace_in_cell(doc, r.cells[1], "3.7", "3.7a",
                    "Original: '3.7'. Two subcodes were both numbered 3.7 (Child's relationship with substitute caregivers; Substitute caregivers). Renumbered 3.7a and 3.7b.")
    r = find_row(t, "3. Separation", lambda s: s.startswith("3.7") and "relationship" not in s)
    replace_in_cell(doc, r.cells[1], "3.7", "3.7b", "Original: '3.7'. See the comment on 3.7a.")

    # second half (codes carried over from the child codebook)
    r = find_row(t, "1. Child Current", lambda s: s.startswith("1.1"))
    comment_on(doc, r.cells[0],
               "From here on, the table repeats the child codebook. Its section numbers (1., 2., 4., ...) overlap with the parent sections above "
               "(1.Work/employment, 2.Current family, 3. Separation, 4. Reunification), so e.g. '4.13' can mean two different codes. "
               "Not changed in V1. In our analysis we refer to the parent sections as W1.x, CF2.x, S3.x and R4.x.")
    r = find_row(t, "1. Child Current", lambda s: s.startswith("1.6"))
    comment_on(doc, r.cells[1],
               f"In MAXQDA, {U['1.6']['maxqda'].get('Afterschool', 0)} segments were coded with a separate top-level code 'Afterschool'. "
               "We treated them as 1.6. Please confirm, or add Afterschool as its own code.")
    r = find_row(t, "2. Past school", lambda s: s.startswith("2.5") and "Other support" in s)
    replace_in_cell(doc, r.cells[1], "2.5", "2.5a", "Original: '2.5'. Two subcodes in this section were both numbered 2.5. Renumbered 2.5a and 2.5b.")
    r = find_row(t, "2. Past school", lambda s: s.startswith("2.5") and "Programs" in s)
    replace_in_cell(doc, r.cells[1], "2.5", "2.5b", "Original: '2.5'. See the comment on 2.5a.")

    r = find_row(t, "4. Separation experiences", lambda s: s.startswith("4.8"))
    comment_on(doc, r.cells[1], "4.8, 4.9 and 4.11 have no definition, and none of them was used in the parent coding. Keep (with definitions) or remove? Not changed in V1.")
    r = find_row(t, "4. Separation experiences", lambda s: s.startswith("4.12"))
    tmpl = [x for x in r.cells[1].paragraphs[0].runs if x.text.strip()][0]
    fill_empty_cell(doc, r.cells[2], tmpl,
                    "The child's perception of the separation, as reported by the parent, including the influence of separation and positive aspects of separation.",
                    "Original: empty. Wording adapted from the child codebook (4.12) to the parent's report. "
                    f"In MAXQDA the parent segments were coded 'separation > CH_perception' ({U['4.12']['n']} segments).")

    r = find_row(t, "6. Current family", lambda s: s.startswith("6.8"))
    replace_in_cell(doc, r.cells[2], "mom", "dad",
                    "Original: 'Moments when the child feels close to mom.' Same text as 6.5; 6.8 is Closeness with father.")
    r = find_row(t, "6. Current family", lambda s: s.startswith("6.14"))
    replace_in_cell(doc, r.cells[2], "at elementary school", "in the family",
                    "Original: '...experienced at elementary school' (same text as 2.6). 6.14 is under Current family experience.")

    r = find_row(t, "9. Child mental health", lambda s: s.startswith("9.1 "))
    replace_in_cell(doc, r.cells[2], r.cells[2].text.strip(), "The child's mental health status as perceived by the parent",
                    "Original: 'Self-perceived mental health status' (copied from the child codebook). In the parent interviews this code holds the parent's view of the child's mental health.")
    r = find_row(t, "9. Child mental health", lambda s: s.startswith("9.9"))
    replace_in_cell(doc, r.cells[2], "improve mental health", "improve the child's mental health",
                    "Original: '...needed to improve mental health'.")
    r = find_row(t, "10.", lambda s: "Confidence" in s)
    comment_on(doc, r.cells[1], "10.2 and 10.3 have no definition here (the child codebook has them), and neither was used in the parent coding. Keep or remove? Not changed in V1.")
    r = find_row(t, "12.", lambda s: True)
    replace_in_cell(doc, r.cells[2], r.cells[2].text.strip(), "The parent's description or evaluation of themselves (e.g., as a parent)",
                    f"Original: 'Children's description of themselves' (copied from the child codebook). In the parent interviews, the {U['12']['n']} segments coded 'Self evaluation' are the parent describing him- or herself (e.g., 'I don't consider myself a great mother').")
    r = find_row(t, "13.", lambda s: True)
    mx13 = U["13"]["maxqda"]
    replace_in_cell(doc, r.cells[2], r.cells[2].text.strip(), "How the child describes or evaluates the parent, as reported by the parent",
                    "Original: 'Friends' description about the child participant' (copied from the child codebook). In the parent coding this code itself was not used; "
                    f"MAXQDA has a separate code 'CH_evaluate_parent' ({sum(mx13.values())} segments: the parent's report of how the child describes the parent), which we treated as the parent version of 13. "
                    "Please confirm, or keep 13 as it was and add CH_evaluate_parent as a new code.")

    add_legend(doc, extra="The orange shading in the second half of the table (codes carried over from the child codebook) was already in the original document and is unchanged.")
    rows = [
        ("2.Current family", "2.4b Coping with father-child conflicts",
         "How the parents or the child cope with conflicts between the father and the indexed child (counterpart of 2.4 for the father).",
         use_text(U["CF2.4b"])),
        ("2.Current family", "2.5c Father-child conflicts",
         "Difficulties or conflicts in the relationship between the father and the indexed child (counterpart of 2.3 for the father).",
         use_text(U["CF2.5c"])),
        ("2.Current family", "2.10 Interaction focus",
         "What the parent's interactions with the indexed child mainly revolve around (e.g., schoolwork and grades, daily routines, leisure activities).",
         use_text(U["CF2.10"])),
        ("2.Current family", "2.11 Educational expectations",
         "The parents' expectations, hopes or worries about the child's education and academic performance (e.g., grades, test scores, college).",
         use_text(U["CF2.11"])),
        ("2.Current family", "2.12 Support needed",
         "Support or resources the family currently needs but does not have (e.g., parenting resources, community or parent-child activities).",
         use_text(U["CF2.12"])),
        ("3. Separation", "3.15 Adult who accompanied the child to China",
         "Who took the child to China at the start of the separation and how, including whether that adult stayed with the child in China for a while.",
         use_text(U["S3.15"])),
        ("3. Separation", "3.16 Resources / support during separation",
         "Help, advice or resources the parents received (or did not receive) about the separation or the child's care while the child was in China.",
         use_text(U["S3.16"])),
        ("4. Reunification", "4.14 Challenges in the reunification process",
         "Practical, legal or administrative difficulties in bringing the child back to the US (e.g., visas, documents, citizenship).",
         use_text(U["R4.14"], " Note: the number 4.14 is also used for 'Advice for separated parents' in the second half of this codebook.")),
        ("Parent mental health", "PMH.1 Mental health status",
         "The parent's self-rated or self-described mental health, including the 0-10 rating and the reasons given for it.",
         use_text(U["PMH.1"])),
        ("Parent mental health", "PMH.2 Relaxed / positive experiences",
         "Situations or activities in which the parent feels happy or relaxed.",
         use_text(U["PMH.2"])),
        ("Parent mental health", "PMH.3 Stressed / negative experiences",
         "Situations in which the parent feels stressed, upset or unhappy, and the sources of that stress.",
         use_text(U["PMH.3"])),
        ("Parent mental health", "PMH.4 Sleep",
         "The parent's sleep: hours, timing, quality, waking at night, and tiredness during the day.",
         use_text(U["PMH.4"])),
        ("Spouse mental health", "--",
         "The parent's description or rating of the spouse's mental health or emotional state.",
         use_text(U["SMH"])),
        ("Child personality", "--",
         "The parent's description of the indexed child's personality, temperament or typical behavior.",
         use_text(U["CP"])),
        ("Recent life", "--",
         "How the parent and the family have been doing recently, usually in answer to the opening question of the interview.",
         use_text(U["RL"])),
        ("Culture", "--",
         "Chinese culture, language and values in the family, including the child's connection to Chinese culture and the parents' efforts to pass it on.",
         use_text(U["CU"])),
        ("1. Child Current School Experiences", "1.G General experience",
         "The parent's general description of how the child is doing at the current school (e.g., overall adjustment, grade, academic performance).",
         use_text(U["1.G"])),
        ("2. Past school experiences", "2.G General experience",
         "The parent's general description of the child's experience in the first school(s) in the US (preschool/elementary school), e.g., overall adjustment and performance.",
         use_text(U["2.G"])),
        ("3. Child peer connection", "--",
         "The child's friends and peer relationships as described by the parent (e.g., number of friends, who the child plays with).",
         use_text(U["3"])),
        ("9. Child mental health", "9.10 Influencing factors",
         "Factors the parent believes affect the child's mental health, positively or negatively (e.g., family time, schoolwork, games, the parents' own behavior).",
         use_text(U["9.10"])),
    ]
    append_new_table(doc, t,
                     "Codes used in the MAXQDA coding but not in the original codebook (added in V1)",
                     "These 20 codes appear in the consensus coding exported from MAXQDA but have no entry above. Code numbers are proposals: codes that fit an existing section continue its numbering; "
                     "the new sections use short labels (PMH = parent mental health). Definitions are drafts for the coding team to confirm or revise.",
                     rows)
    doc.save(out)


if __name__ == "__main__":
    build_child("child_merged.docx", "Child Qualitative codebook (primary) V1.docx")
    build_parent("parent_merged.docx", "Parent Qualitative codebook (primary) V1.docx")
    print("ok")
