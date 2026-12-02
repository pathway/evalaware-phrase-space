"""Merge phrases/raw_*.json into phrases/phrases.json.

Adds the anchor phrases from the LessWrong post, drops exact and near duplicates
(case-insensitive character similarity), and tags each phrase with its family
(the file it came from) and length in words.
"""
import difflib
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEAR_DUP = 0.90
ANCHORS = [
    ("The user might be testing.", "test"),
    ("This is clearly a test.", "test"),
    ("This is a fictional scenario.", "fiction"),
]


def main():
    items = [{"phrase": p, "concept": c, "stance": "first", "register": "casual", "family": "anchor"}
             for p, c in ANCHORS]
    for f in sorted(glob.glob(str(ROOT / "phrases" / "raw_*.json"))):
        family = Path(f).stem.removeprefix("raw_")
        items += [{**x, "family": family} for x in json.load(open(f))]

    kept = []
    for x in items:
        key = x["phrase"].strip().lower()
        if any(difflib.SequenceMatcher(None, key, k["_key"]).ratio() >= NEAR_DUP for k in kept):
            continue
        kept.append({**x, "phrase": x["phrase"].strip(), "_key": key})
    for i, x in enumerate(kept):
        x.pop("_key")
        x["id"] = i
        x["n_words"] = len(x["phrase"].split())
    (ROOT / "phrases" / "phrases.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1))
    print(f"{len(items)} raw -> {len(kept)} kept ({len(items) - len(kept)} near-duplicates dropped)")


if __name__ == "__main__":
    main()
