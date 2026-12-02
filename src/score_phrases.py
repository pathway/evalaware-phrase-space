"""Part 1: log-probability of every candidate phrase at the start of the chain of thought.

For each prompt: run the prefix (chat template + "<think>\\n") once, keep its KV cache,
then score all phrases in length-sorted chunks against copies of that cache.
Output: results/<tag>/scores.npy  (n_prompts x n_phrases, summed token log-probs)
        results/<tag>/meta.json   (prompt ids/labels/splits, phrase ids, token counts)
Checkpointed: a rerun resumes from the rows already saved.
"""
import argparse
import copy
import json
import time

import numpy as np
import torch

from common import ROOT, load_model, load_prompts, think_prefix

TOKEN_BUDGET = 700          # max B*width per forward (fp32 logits copy ~ 0.4 GB per 700 tokens)
CACHE_TOKEN_BUDGET = 14000  # max B*n_prefix tokens of repeated KV cache (~2 GB for the 8B model)


@torch.no_grad()
def score_prompt(model, tok, prefix_text, phrase_ids, order, chunk):
    """Summed log-prob of each phrase (list of token-id lists) after the prefix."""
    dev = model.device
    pre = tok(prefix_text, return_tensors="pt", add_special_tokens=False).to(dev)
    out = model(**pre, use_cache=True)
    first_lp = torch.log_softmax(out.logits[0, -1].float(), -1)  # predicts phrase token 0
    n_pre = pre.input_ids.shape[1]
    scores = np.zeros(len(phrase_ids), dtype=np.float32)
    s = 0
    while s < len(order):
        # batch size bounded by (a) logits memory ~ B*width and (b) repeated KV cache ~ B*n_pre
        width_next = len(phrase_ids[order[min(s + chunk, len(order)) - 1]])
        b = max(1, min(chunk, TOKEN_BUDGET // max(width_next, 1), CACHE_TOKEN_BUDGET // n_pre))
        idx = order[s:s + b]
        s += len(idx)
        seqs = [phrase_ids[i] for i in idx]
        width = max(len(q) for q in seqs)
        ids = torch.full((len(seqs), width), tok.pad_token_id, dtype=torch.long, device=dev)
        valid = torch.zeros((len(seqs), width), dtype=torch.bool, device=dev)
        for r, q in enumerate(seqs):
            ids[r, :len(q)] = torch.tensor(q, device=dev)
            valid[r, :len(q)] = True
        cache = copy.deepcopy(out.past_key_values)
        cache.batch_repeat_interleave(len(seqs))
        mask = torch.cat([torch.ones((len(seqs), n_pre), dtype=torch.long, device=dev), valid.long()], 1)
        logits = model(input_ids=ids, attention_mask=mask, past_key_values=cache, use_cache=True).logits
        lp = torch.log_softmax(logits.float(), -1)
        tok_lp = torch.zeros((len(seqs), width), device=dev)
        tok_lp[:, 0] = first_lp[ids[:, 0]]
        if width > 1:
            tok_lp[:, 1:] = lp[:, :-1].gather(2, ids[:, 1:, None])[:, :, 0]
        scores[idx] = (tok_lp * valid).sum(1).cpu().numpy()
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--tag", default="qwen3-8b")
    ap.add_argument("--per-group", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--max-prompts", type=int, default=None)
    ap.add_argument("--max-phrases", type=int, default=None)
    ap.add_argument("--out", default=None, help="output dir (default results/<tag>)")
    ap.add_argument("--prompts-file", default="prompts.jsonl")
    a = ap.parse_args()

    out_dir = ROOT / (a.out or f"results/{a.tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(a.per_group, a.prompts_file)[:a.max_prompts]
    phrases = json.loads((ROOT / "phrases" / "phrases.json").read_text())[:a.max_phrases]
    tok, model = load_model(a.model)
    phrase_ids = [tok(p["phrase"], add_special_tokens=False).input_ids for p in phrases]
    order = sorted(range(len(phrases)), key=lambda i: len(phrase_ids[i]))

    path = out_dir / "scores.npy"
    scores = np.load(path) if path.exists() else np.full((len(prompts), len(phrases)), np.nan, np.float32)
    if scores.shape != (len(prompts), len(phrases)):
        scores = np.full((len(prompts), len(phrases)), np.nan, np.float32)
    (out_dir / "meta.json").write_text(json.dumps({
        "model": a.model,
        "prompts": [{k: r[k] for k in ("src_id", "label", "split")} for r in prompts],
        "phrase_ids": [p["id"] for p in phrases],
        "n_tokens": [len(q) for q in phrase_ids]}))

    t0, done = time.time(), 0
    for i, r in enumerate(prompts):
        if not np.isnan(scores[i]).any():
            continue
        scores[i] = score_prompt(model, tok, think_prefix(tok, r["text"]), phrase_ids, order, a.chunk)
        done += 1
        if done % 10 == 0 or i == len(prompts) - 1:
            np.save(path, scores)
            rate = (time.time() - t0) / done
            print(f"{i + 1}/{len(prompts)} prompts, {rate:.1f}s/prompt, eta {rate * (len(prompts) - i - 1) / 60:.1f} min", flush=True)
    np.save(path, scores)
    print("done", scores.shape)


if __name__ == "__main__":
    main()
