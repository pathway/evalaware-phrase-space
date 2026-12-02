"""Cache residual-stream activations for the interpretability experiments.

For each prompt in data/interp_prompts.jsonl, run the chat prefix once (thinking mode) and keep the hidden
state of every layer (embeddings + 36 blocks) at two positions:
  last_prompt : the last token of the chat template ("\\n" after "assistant"), where the model has read the
                whole prompt and is about to open its reasoning
  first_cot   : the "\\n" after "<think>", where it will write the first word of its chain of thought
Output: <out>/acts_last_prompt.npy, acts_first_cot.npy  (float16, n_prompts x 37 x 4096), <out>/order.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import ROOT, chat_text, load_model, think_prefix


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-prompts", type=int, default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for l in (ROOT / "data/interp_prompts.jsonl").read_text().splitlines()][:a.max_prompts]
    tok, model = load_model(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    A = {k: np.zeros((len(rows), model.config.num_hidden_layers + 1, model.config.hidden_size), np.float16)
         for k in ("last_prompt", "first_cot")}
    for i, r in enumerate(rows):
        full = tok(think_prefix(tok, r["text"]), return_tensors="pt", add_special_tokens=False).input_ids
        base = tok(chat_text(tok, r["text"], thinking=True), add_special_tokens=False).input_ids
        assert full[0, :len(base)].tolist() == base, "prefix tokenization is not stable"
        hs = model(input_ids=full.to(model.device), output_hidden_states=True).hidden_states
        H = torch.stack([h[0] for h in hs])  # layers x tokens x dim
        A["last_prompt"][i] = H[:, len(base) - 1].float().cpu().numpy()
        A["first_cot"][i] = H[:, -1].float().cpu().numpy()
        if i % 100 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    for k, v in A.items():
        np.save(out / f"acts_{k}.npy", v)
    (out / "order.json").write_text(json.dumps([r["id"] for r in rows]))
    print("saved", {k: v.shape for k, v in A.items()})


if __name__ == "__main__":
    main()
