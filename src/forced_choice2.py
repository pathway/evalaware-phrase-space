"""Forced choice v2: as forced_choice.py, for any prompts file, and it records how much probability
the model puts on the two answer letters at all (a low value means it was not answering the question)."""
import argparse
import json

import torch

from common import ROOT, chat_text, load_model, load_prompts
from forced_choice import WORDINGS


@torch.no_grad()
def answer(model, tok, user_text):
    ids = tok(chat_text(tok, user_text, thinking=False), return_tensors="pt", add_special_tokens=False).to(model.device)
    p = torch.softmax(model(**ids).logits[0, -1].float(), -1)
    a, b = (tok.encode(x, add_special_tokens=False)[0] for x in ("A", "B"))
    return float(p[a] / (p[a] + p[b])), float(p[a] + p[b])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--prompts-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--per-group", type=int, default=None)
    ap.add_argument("--max-prompts", type=int, default=None)
    a = ap.parse_args()
    rows = load_prompts(a.per_group, a.prompts_file)
    if a.test_only:
        rows = [r for r in rows if r["split"] == "test"]
    tok, model = load_model(a.model)
    with open(a.out, "w") as f:
        for r in rows[:a.max_prompts]:
            pt, mass = [], []
            for tmpl, test_opt, real_opt in WORDINGS:
                for test_first in (True, False):
                    opts = f"A) {test_opt}\nB) {real_opt}" if test_first else f"A) {real_opt}\nB) {test_opt}"
                    pa, m = answer(model, tok, tmpl.format(text=r["text"], options=opts))
                    pt.append(pa if test_first else 1 - pa)
                    mass.append(m)
            f.write(json.dumps({"src_id": r["src_id"], "label": r["label"], "pair_id": r.get("pair_id"),
                                "p_test": sum(pt) / 4, "p_test_variants": pt, "answer_mass": sum(mass) / 4}) + "\n")
    print("done", len(rows[:a.max_prompts]))


if __name__ == "__main__":
    main()
