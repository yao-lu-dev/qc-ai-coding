"""Extract the approved Codebook V1 (child + parent docx) into codebook_v1.json.

V1 = original codebooks + corrections + emerging codes (approved by Shaobing Su, 2026-11-02).
For each canonical code id used in the study (codebook.code_ids) we record the docx category,
code name and definition verbatim. Emerging codes (V1's extra table) are placed in their section.

  python tools/extract_codebook_v1.py --child "<Child ... V1.docx>" --parent "<Parent ... V1.docx>"
"""
import argparse, json, re, sys
import docx

sys.path.insert(0, ".")
import codebook as cb

PARENT_SECTION = {"1": "W", "2": "CF", "3": "S", "4": "R"}
NEW_PARENT = {  # V1 extra-table label -> canonical id
    "2.4b": "CF2.4b", "2.5c": "CF2.5c", "2.10": "CF2.10", "2.11": "CF2.11", "2.12": "CF2.12",
    "3.15": "S3.15", "3.16": "S3.16", "4.14": "R4.14", "1.G": "1.G", "2.G": "2.G", "9.10": "9.10",
    "PMH.1": "PMH.1", "PMH.2": "PMH.2", "PMH.3": "PMH.3", "PMH.4": "PMH.4",
}
NEW_PARENT_BY_CAT = {"Spouse mental health": "SMH", "Child personality": "CP", "Recent life": "RL",
                     "Culture": "CU", "3. Child peer connection": "3"}


def clean(s):
    return re.sub(r"\s+", " ", s.replace("’", "'").replace("‘", "'")).strip()


def split_sub(sub):
    """'2.5a Other support' -> ('2.5a', 'Other support'); 'Feelings about the work' -> (None, ...)."""
    m = re.match(r"^([0-9]+\.[0-9]+[a-z]?|[A-Z]+\.[0-9G]+|[0-9]+\.G)\.?\s+(.*)$", sub)
    return (m.group(1), m.group(2)) if m else (None, sub)


def cat_name(cat):
    return re.sub(r"^[0-9]+\.\s*", "", cat).strip()


def rows(path):
    d = docx.Document(path)
    out = []
    for ti, t in enumerate(d.tables):
        for r in t.rows[1:]:
            c = [clean(x.text) for x in r.cells]
            out.append(dict(table=ti, cat=c[0], sub=c[1], definition=c[2]))
    return out


def child_map(path):
    res = {}
    for r in rows(path):
        num, name = split_sub(r["sub"])
        if num is None:  # '__' / '--' rows: 8, 12, 13, 14
            cid = re.match(r"^([0-9]+)", r["cat"]).group(1)
            name = cat_name(r["cat"])
        else:
            cid = num
        res[cid] = dict(category=r["cat"], name=name, definition=r["definition"], added_in_v1=r["table"] == 1)
    return res


def parent_map(path):
    res, section, w = {}, "parent", 0
    for r in rows(path):
        if r["table"] == 1:  # emerging codes
            num, name = split_sub(r["sub"])
            cid = NEW_PARENT[num] if num else NEW_PARENT_BY_CAT[r["cat"]]
            if num is None:
                name = cat_name(r["cat"])
            res[cid] = dict(category=r["cat"], name=name, definition=r["definition"], added_in_v1=True)
            continue
        if r["cat"].startswith("1. Child"):
            section = "child"
        num, name = split_sub(r["sub"])
        if section == "parent":
            sec = re.match(r"^([0-9]+)", r["cat"]).group(1)
            if sec == "1":
                w += 1
                cid = f"W1.{w}"
            else:
                cid = PARENT_SECTION[sec] + num
        else:
            if num is None:
                cid = re.match(r"^([0-9]+)", r["cat"]).group(1)
                name = cat_name(r["cat"])
            else:
                cid = num
        res[cid] = dict(category=r["cat"], name=name, definition=r["definition"], added_in_v1=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", required=True)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--out", default="codebook_v1.json")
    a = ap.parse_args()
    out = {"version": "v1", "approved": "Shaobing Su, email 2026-11-02 ('The updated code books look great!')",
           "sources": {"child": a.child.split("/")[-1], "parent": a.parent.split("/")[-1]}}
    for side, m in (("child", child_map(a.child)), ("parent", parent_map(a.parent))):
        ids = cb.code_ids(side)
        missing = [i for i in ids if i not in m or not m[i]["definition"]]
        assert not missing, (side, missing)
        # keep docx order, but place each emerging code at the end of its own section
        order = [k for k in m if k in ids and not m[k]["added_in_v1"]]
        for k in [k for k in m if k in ids and m[k]["added_in_v1"]]:
            same = [i for i, x in enumerate(order) if m[x]["category"] == m[k]["category"]]
            order.insert(same[-1] + 1 if same else len(order), k)
        out[side] = [dict(id=k, **m[k]) for k in order]
        print(side, len(order), "codes;", sum(m[k]["added_in_v1"] for k in order), "added in V1;",
              "not used in study:", sorted(set(m) - set(ids)))
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
