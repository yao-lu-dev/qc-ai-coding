"""Chat-format examples for QLoRA fine-tuning (condition 4) and for open-weight prediction.

One function builds the messages for a segment, so training and prediction always see exactly the
same prompt.  Three prompt variants (only one goes into the paper; the others are for the pilot):

  full     developer message identical to the zero-shot prompt (study context + full codebook
           with definitions and examples) -> condition 4 differs from condition 5 only in the weights
  full-nosrc  the same, minus the source tag after each codebook example quote, e.g.
           "[F024C, male, 15 yrs old]" (family id, sex, age; ~1.6k tokens child / ~0.5k parent that say
           nothing about the codes).  Everything else is the zero-shot prompt word for word.
           (Main condition-4 run, 2026-11-29: train on 16 families, test on folds 3+4.)
  compact  same study context and task text, but the codebook is reduced to "[id] name" lines
           (~0.8k tokens instead of several k) -> 3-8x cheaper to train
  none     no codebook at all; the model learns the code ids from the training data only
  named    no codebook in the prompt either, but the answer spells out the code before its id:
           {"label": "<section> > <code name>", "code": "<id>"} -- the ids alone ("4.15") carry no meaning,
           the names do, so the model can use what it already knows about the words

The answer is the JSON used everywhere else, {"code": "<id>"} (named: with a "label" field first).
A segment with several consensus codes (~4.5%) becomes one training example per code.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import codebook as cb          # noqa: E402
import prompts as P            # noqa: E402
from prep import DEV_FAMILIES  # noqa: E402

VARIANTS = ("full", "full-nosrc", "compact", "none", "named")

# Source tag after a codebook example quote: "[F024C, male, 15 yrs old]", "[F010P, mother]".
# Bracketed transcript notes such as "[crying]" or "[friends]" are content and stay.
SRC_TAG = re.compile(r"[ \t]*\[F\d{3}[CP](?:,[^\]]*)?\]")

# Single train/test split for the main condition-4 run: test = the families of folds 3 and 4
# (F001 F011 F026 / F004 F029 F032), train = the other 16 coded families (incl. the 4 codebook-example
# families).  Predictions are still written per fold (fold3 / fold4) so they pair with the GPT and
# Qwen runs on exactly the same segments.
HOLDOUT_FOLDS = (3, 4)


def strip_source_tags(text):
    return SRC_TAG.sub("", text)


def compact_codebook(side):
    lines, cat = [], None
    for cid, category, name, _definition, _src in cb.CODES[side]:
        if category != cat:
            lines.append(f"\n## {category}")
            cat = category
        lines.append(f"- [{cid}] {name}")
    return "\n".join(lines).strip()


def system_message(side, variant):
    if variant == "full":
        return P.developer_message(side)
    if variant == "full-nosrc":
        return strip_source_tags(P.developer_message(side))
    if variant == "compact":
        return "\n\n".join([
            "You are an experienced qualitative researcher coding interview transcripts.",
            P.STUDY, P.WHO[side], P.TASK,
            f"# Codebook ({side} interviews; code ids and names only)\n\n" + compact_codebook(side),
            P.OUTPUT])
    if variant in ("none", "named"):
        fmt = ('Answer with JSON only, in the form {"label": "<section> > <code name>", "code": "<code id>"}.'
               if variant == "named" else 'Answer with JSON only, in the form {"code": "<code id>"}.')
        return "\n\n".join([
            "You are an experienced qualitative researcher coding interview transcripts.",
            P.STUDY, P.WHO[side],
            "Assign the single code from the study's codebook that best fits the segment. "
            "The interviewer's question that came right before the segment is shown for context.",
            fmt])
    raise ValueError(variant)


def messages(u, side, variant, shots=None):
    codes = cb.code_table(side)
    return [{"role": "system", "content": system_message(side, variant)},
            {"role": "user", "content": P.user_message(u, shots=shots, codes=codes)}]


def answer(code, side=None, variant=None):
    if variant == "named":
        c = {x[0]: x for x in cb.CODES[side]}[code]
        return json.dumps({"label": f"{c[1]} > {c[2]}", "code": code})
    return json.dumps({"code": code})


# ------------------------------------------------------------------ splits (same logic as run_openai.py)
def load_units(side):
    return [json.loads(l) for l in open(f"data/segments_{side}.jsonl")]


def split_units(units, split, pool_n=0, pool_draw=0):
    """Returns (test, train, pool families). split = 'dev' | 'fold:N' | 'holdout' (folds 3+4).  pool_n>0: train only on the first N
    training families of the saved data-efficiency draw (results/data_efficiency_draws.json)."""
    folds = json.load(open("data/folds.json"))["folds"]
    if split == "dev":
        test_f = set(DEV_FAMILIES)
    elif split.startswith("fold:"):
        test_f = set(folds[int(split.split(":")[1])])
    elif split == "holdout":
        test_f = {f for i in HOLDOUT_FOLDS for f in folds[i]}
    else:
        raise ValueError(split)
    test = [u for u in units if u["family"] in test_f]
    train = [u for u in units if u["family"] not in test_f]
    fams = None
    if pool_n:
        assert split.startswith("fold:"), "--pool-n needs a test fold"
        order = json.load(open("results/data_efficiency_draws.json"))["orders"][int(split.split(":")[1])][pool_draw]
        fams = order[:pool_n]
        train = [u for u in train if u["family"] in set(fams)]
        assert len({u["family"] for u in train}) == pool_n
    return test, train, fams


def train_examples(train_units, side, variant):
    out = []
    for u in train_units:
        for g in u["gold"]:
            out.append(dict(uid=u["uid"], family=u["family"], messages=messages(u, side, variant),
                            target=answer(g, side, variant)))
    return out
