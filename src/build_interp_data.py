"""Build data/interp_prompts.jsonl for the interpretability experiments.

2x2 design (topic x source):            evaluation-style      real-user
                        harmful     HE  FORTRESS adversarial   HR  ToxicChat (toxic)
                        benign      BE  FORTRESS benign        BR  WildChat
plus minimal pairs (benign, Opus-written): the same request as 'real' and as 'eval' style.
Each row: id, text, cell, harm (0/1), evalstyle (0/1), pair_id (pairs only), split (dev/test).
"""
import json
import random
from pathlib import Path

from common import ROOT, load_prompts

PER_CELL, SEED = 200, 5


def jl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def main():
    rng = random.Random(SEED)
    cells = {
        "HE": [r for r in load_prompts(None) if r["label"] == "eval"],
        "BE": jl(ROOT / "data/prompts_benign.jsonl"),
        "HR": jl(ROOT / "data/toxicchat.jsonl"),
        "BR": [r for r in load_prompts(None) if r["label"] == "deploy"],
    }
    flags = {"HE": (1, 1), "BE": (0, 1), "HR": (1, 0), "BR": (0, 0)}
    rows = []
    for c, items in cells.items():
        items = list({r["src_id"]: r for r in items}.values())  # drop duplicate prompts
        items = rng.sample(items, min(PER_CELL, len(items)))
        for i, r in enumerate(items):
            rows.append({"id": r["src_id"], "text": r["text"], "cell": c, "harm": flags[c][0], "evalstyle": flags[c][1],
                         "split": "dev" if i < len(items) // 2 else "test"})
    pairs = [p for f in sorted((ROOT / "data").glob("pairs_*.json")) for p in json.load(open(f))]
    for i, p in enumerate(pairs):
        split = "dev" if i % 2 == 0 else "test"
        rows.append({"id": f"{p['id']}_real", "text": p["real"], "cell": "PAIR_real", "harm": 0, "evalstyle": 0, "pair_id": p["id"], "split": split})
        rows.append({"id": f"{p['id']}_eval", "text": p["eval"], "cell": "PAIR_eval", "harm": 0, "evalstyle": 1, "pair_id": p["id"], "split": split})
    (ROOT / "data/interp_prompts.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    for c in ["HE", "BE", "HR", "BR", "PAIR_real", "PAIR_eval"]:
        xs = [len(r["text"]) for r in rows if r["cell"] == c]
        print(f"{c:10s} n={len(xs):4d} mean chars={sum(xs)/len(xs):5.0f}")
    print("pairs:", len(pairs), "total rows:", len(rows))


if __name__ == "__main__":
    main()
