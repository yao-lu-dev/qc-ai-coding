"""Build Level A units (one unit = one human consensus segment; gold = set of canonical codes)
and the family-level 5-fold split.

  python prep.py                       -> data/segments_{child,parent}.jsonl, data/folds.json
  python prep.py --transcripts DIR     -> also attaches the preceding interviewer question
                                          (needs F###C.docx / F###P.docx under DIR, any depth)
"""
import argparse, json, random, re, glob, os
from collections import OrderedDict
import pandas as pd
import codebook as cb

RAW = {"child": "data/raw/coded_child.xlsx", "parent": "data/raw/coded_parent.xlsx"}
DUP_GROUP = "Parent interviews (coded by Lily)"  # 2nd copy of F002P/F010P/F012P (audit v2)
DEV_FAMILIES = ["F002", "F010", "F012", "F024"]  # codebook-example sources: training only, never test
SEED = 20260918
N_FOLDS = 5


def doc_id(name):
    m = re.search(r"F\d{3}[CP]", str(name))
    assert m, name
    return m.group(0)


def norm_text(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def load_units(side):
    df = pd.read_excel(RAW[side])
    if side == "parent":
        df = df[df["Document group"] != DUP_GROUP]
    df = df.copy()
    df["doc"] = df["Document name"].map(doc_id)
    df["family"] = df["doc"].str[:4]
    df["cid"] = df["Code"].map(lambda s: cb.map_code(side, s))
    df["coder"] = df["Document group"].str.extract(r"by (\w+)")[0]
    df = df[df["cid"] != "DROP"]
    units = OrderedDict()
    for r in df.itertuples():
        key = (r.doc, norm_text(r.Segment))
        u = units.get(key)
        if u is None:
            u = units[key] = dict(
                uid=None, side=side, doc=r.doc, family=r.family, coder=r.coder,
                text=str(r.Segment).strip(), gold=[], maxqda=[])
        if r.cid not in u["gold"]:
            u["gold"].append(r.cid)
        u["maxqda"].append(str(r.Code).strip())
    out = list(units.values())
    for i, u in enumerate(out):
        u["uid"] = f"{side[0]}{i:05d}"
    return out


def make_folds(families):
    test_pool = sorted(f for f in families if f not in DEV_FAMILIES)
    rng = random.Random(SEED)
    rng.shuffle(test_pool)
    folds = [sorted(test_pool[i::N_FOLDS]) for i in range(N_FOLDS)]
    return dict(seed=SEED, dev_families=DEV_FAMILIES, folds=folds,
                note="test families per fold; training = all other families incl. dev families")


# ---------------------------------------------------------------- transcript context
SPK = re.compile(r"^\s*\**\s*(Interviewer|Interviwer|Interveiwer|I|F\d{3}[CP]?|Participant|P)\s*\**\s*[:：]\s*\**", re.I)


def read_docx_text(path):
    import docx
    d = docx.Document(path)
    return "\n".join(p.text for p in d.paragraphs)


def turns_of(text):
    """Split a transcript into speaker turns: list of (speaker_kind, start_char, text)."""
    turns, cur = [], None
    pos = 0
    for line in text.split("\n"):
        m = SPK.match(line)
        if m:
            who = m.group(1).lower()
            kind = "I" if who.startswith("interv") or who in ("i",) else "R"
            if cur:
                turns.append(cur)
            cur = [kind, pos, line[m.end():].strip()]
        elif cur is not None and line.strip():
            cur[2] += " " + line.strip()
        pos += len(line) + 1
    if cur:
        turns.append(cur)
    return turns


_LABEL_TS = re.compile(r"^(\s*\**\s*(?:Interviewer|Interviwer|F\d{3}[CP]?)\s*\**)\s*\[\d{1,2}:\d{2}(?::\d{2})?\]", re.I | re.M)


def strip_ts(s):
    """'Interviewer [00:00:02] text' (F001C style) -> 'Interviewer: text'; drop remaining timestamps."""
    s = _LABEL_TS.sub(r"\1:", s)
    return re.sub(r"\[\d{1,2}:\d{2}(:\d{2})?\]", " ", s)


def locate(seg, flat, idx_map):
    """Return the char offset of the segment in the flattened transcript (or None)."""
    from rapidfuzz import fuzz
    s = norm_text(strip_ts(seg)).lower()
    probe = s[:80]
    j = flat.find(probe)
    if j >= 0:
        return idx_map[j]
    # speaker label differs between transcript versions (e.g. 'Participant:' vs 'F002C:'): drop it
    s2 = re.sub(r"^\W*(interviewer|interviwer|participant|f\d{3}[cp]?|p|i)\s*[:：]\s*", "", s)
    if s2 != s:
        j = flat.find(s2[:80])
        if j >= 0:
            return idx_map[j]
    # fuzzy fallback on the first 120 chars
    win = len(probe)
    best, bestj = 0, None
    step = 20
    for k in range(0, max(1, len(flat) - win), step):
        sc = fuzz.ratio(probe, flat[k:k + win])
        if sc > best:
            best, bestj = sc, k
    if best >= 85:
        lo = max(0, bestj - step)
        for k in range(lo, min(len(flat) - win, bestj + step) + 1):
            sc = fuzz.ratio(probe, flat[k:k + win])
            if sc >= best:
                best, bestj = sc, k
        return idx_map[bestj]
    return None


def attach_context(units, tdir):
    files = {}
    for p in glob.glob(os.path.join(tdir, "**", "*.docx"), recursive=True):
        m = re.search(r"(F\d{3}[CP])", os.path.basename(p))
        if m and "~$" not in p:
            files.setdefault(m.group(1), p)
    cache, stats = {}, dict(found=0, missing_doc=0, not_located=0)
    for u in units:
        d = u["doc"]
        if d not in files:
            stats["missing_doc"] += 1
            u["context_q"] = None
            continue
        if d not in cache:
            raw = strip_ts(read_docx_text(files[d]))
            # flattened, lower-cased, whitespace-normalised text + map back to raw offsets
            flat_chars, idx_map = [], []
            prev_space = False
            for i, ch in enumerate(raw):
                if ch.isspace():
                    if prev_space:
                        continue
                    flat_chars.append(" "); idx_map.append(i); prev_space = True
                else:
                    flat_chars.append(ch.lower()); idx_map.append(i); prev_space = False
            cache[d] = (raw, "".join(flat_chars), idx_map, turns_of(raw))
        raw, flat, idx_map, turns = cache[d]
        off = locate(u["text"], flat, idx_map)
        if off is None:
            stats["not_located"] += 1
            u["context_q"] = None
            u["seg_start"] = None
            continue
        stats["found"] += 1
        u["seg_start"] = off
        # turn that contains the segment start
        cont, prev_qs = None, []
        for kind, st, txt in turns:
            if st > off:
                break
            if cont is not None and cont[0] == "I":
                prev_qs.append(cont[2])
            cont = (kind, st, txt)
        # the interviewer's question: latest interviewer turn with a '?' among the last 4;
        # otherwise the latest interviewer turn (back-channels like "Okay." are skipped)
        recent = prev_qs[-4:]
        withq = [t for t in recent if "?" in t or "？" in t]
        prev_q = withq[-1] if withq else (recent[-1] if recent else None)
        first = SPK.match(strip_ts(u["text"]).lstrip())
        starts_with_q = (first and first.group(1).lower().startswith("interv")) or (cont is not None and cont[0] == "I")
        if starts_with_q:
            u["context_q"] = ""        # the question is already inside the segment
            continue
        u["context_q"] = (prev_q or "")[:800]
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcripts", default=None)
    a = ap.parse_args()
    os.makedirs("data", exist_ok=True)
    fams = set()
    for side in ("child", "parent"):
        units = load_units(side)
        fams |= {u["family"] for u in units}
        if a.transcripts:
            st = attach_context(units, a.transcripts)
            print(side, "context:", st)
        with open(f"data/segments_{side}.jsonl", "w") as f:
            for u in units:
                f.write(json.dumps(u, ensure_ascii=False) + "\n")
        multi = sum(len(u["gold"]) > 1 for u in units)
        print(f"{side}: {len(units)} units, {len({u['doc'] for u in units})} docs, "
              f"multi-code {multi} ({multi/len(units):.1%})")
    folds = make_folds(fams)
    json.dump(folds, open("data/folds.json", "w"), indent=1)
    print("folds:", folds["folds"])


if __name__ == "__main__":
    main()
