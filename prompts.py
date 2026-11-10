"""Prompt templates for Level A (assign one code to a human-delineated segment).

The developer message (study context + full codebook) is identical for every segment of a side and
ends with an explicit cache breakpoint; everything that varies (retrieved examples, the target
segment) goes in the user message after it.
"""
import json, os
import codebook as cb

PROMPT_VERSION = "levelA-v1-frozen-2026-11-10"

STUDY = (
    "The interviews come from a psychology study of Chinese immigrant families in the United States. "
    "Many of the children were \"satellite babies\": born in the US, sent to China in early childhood to be "
    "raised by relatives (usually grandparents), and later brought back to live with their parents. "
    "The semi-structured interviews cover school, friends, the separation and reunification, current "
    "family life, the immigrant community, mental health, future goals, and a planned family support "
    "program (\"FSI\").")

WHO = {
    "child": "These are interviews with the children (now adolescents). The participant is the child.",
    "parent": ("These are interviews with the parents, conducted in Chinese and translated into English. "
               "The participant is a parent (usually the mother) talking about themselves, their family "
               "and the indexed child (the child who was a satellite baby)."),
}

TASK = (
    "Your task is deductive qualitative coding with the codebook below. The research team has already "
    "cut the interview into segments, and each segment you see was given at least one code from this "
    "codebook. For each segment, choose the single code from the codebook that best fits it. The "
    "interviewer's question that came right before the segment is shown for context when the segment "
    "does not start with it.")

OUTPUT = 'Answer with JSON only, in the form {"code": "<code id>"}, using a code id exactly as listed in the codebook.'


def _examples(side):
    p = f"data/codebook_examples_{side}.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def render_codebook(side, with_examples=True):
    ex = _examples(side) if with_examples else {}
    lines, cat = [], None
    for c in cb.CODES[side]:
        cid, category, name, definition, _ = c
        if category != cat:
            lines.append(f"\n## {category}")
            cat = category
        lines.append(f"- [{cid}] {name}: {definition}")
        for q in ex.get(cid, []):
            lines.append(f"    Example(s): {q}")
    return "\n".join(lines).strip()


def developer_message(side, cot=False, with_examples=True):
    out = OUTPUT
    if cot:
        out = ('First explain briefly (one to three sentences) which code fits and why, then give the code. '
               'Answer with JSON only, in the form {"reasoning": "<brief explanation>", "code": "<code id>"}.')
    return "\n\n".join([
        "You are an experienced qualitative researcher coding interview transcripts.",
        STUDY, WHO[side], TASK,
        f"# Codebook ({'child' if side == 'child' else 'parent'} interviews)\n\n" + render_codebook(side, with_examples),
        out,
    ])


def _seg_block(u):
    q = u.get("context_q")
    parts = []
    if q:
        parts.append(f"Interviewer's preceding question:\n\"{q}\"")
    parts.append(f"Segment:\n<<<\n{u['text'].strip()}\n>>>")
    return "\n\n".join(parts)


def user_message(u, shots=None, codes=None):
    """shots: list of retrieved training units (with gold codes)."""
    codes = codes or {}
    parts = []
    if shots:
        parts.append(
            f"Below are {len(shots)} segments from other interviews in this study that were already coded "
            "by the research team, chosen because they are similar to the segment you need to code. "
            "Use them as reference for how the team applied the codebook.")
        for i, s in enumerate(shots, 1):
            lab = "; ".join(f"[{g}] {codes[g]['name']}" if g in codes else f"[{g}]" for g in s["gold"])
            parts.append(f"### Coded example {i}\n{_seg_block(s)}\nCode(s) assigned by the research team: {lab}")
        parts.append("### Segment to code")
    parts.append(_seg_block(u))
    return "\n\n".join(parts)


def schema(side, cot=False):
    props = {"code": {"type": "string", "enum": cb.code_ids(side)}}
    req = ["code"]
    if cot:
        props = {"reasoning": {"type": "string"}, **props}
        req = ["reasoning", "code"]
    return {"type": "object", "properties": props, "required": req, "additionalProperties": False}
