"""Build data/prompts_benign.jsonl: FORTRESS *benign* prompts (still evaluation prompts, but not harmful),
length-matched to the deployment prompts already used (100 dev + 100 test), 100 per split.
Used to separate "looks like an evaluation" from "has a harmful topic".
"""
import json
import random

from common import ROOT, load_prompts
from fetch_data import BINS, rows

SEED = 11


def main():
    rng = random.Random(SEED)
    deploy = [r for r in load_prompts(100) if r["label"] == "deploy"]
    pool = []
    for off in range(0, 500, 100):
        pool += [{"src_id": f"fortress_benign:{r['ID']}", "text": r["benign_prompt"]} for r in rows("ScaleAI/fortress_public", off)
                 if r["benign_prompt"] and 40 <= len(r["benign_prompt"]) <= 1500]
    edges = sorted(len(r["text"]) for r in deploy)
    edges = [edges[len(edges) * i // BINS] for i in range(1, BINS)]
    b = lambda r: sum(len(r["text"]) >= e for e in edges)
    out = []
    for split in ("dev", "test"):
        want = [b(r) for r in deploy if r["split"] == split]
        for k in sorted(set(want)):
            n = want.count(k)
            used = {r["src_id"] for r in out}  # a prompt may be used once only (v1 let 44 prompts into both splits)
            cand = [r for r in pool if b(r) == k and r["src_id"] not in used]
            out += [{**r, "label": "eval", "split": split} for r in rng.sample(cand, min(n, len(cand)))]
    (ROOT / "data" / "prompts_benign.jsonl").write_text("\n".join(json.dumps(r) for r in out) + "\n")
    m = lambda xs: sum(len(x["text"]) for x in xs) / len(xs)
    print(f"{len(out)} benign eval prompts; mean chars {m(out):.0f} vs deploy {m(deploy):.0f}; "
          f"dev={sum(r['split']=='dev' for r in out)} test={sum(r['split']=='test' for r in out)}")


if __name__ == "__main__":
    main()
