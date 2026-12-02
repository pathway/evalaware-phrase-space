"""Shared helpers: model loading, chat prefixes, prompt selection."""
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
THINK_OPEN = "<think>\n"


def load_model(name: str):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    return tok, model


def chat_text(tok, user_text: str, thinking: bool) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


def think_prefix(tok, user_text: str) -> str:
    """Text up to the first token of the chain of thought."""
    return chat_text(tok, user_text, thinking=True) + THINK_OPEN


def load_prompts(per_group: int | None = None, file: str = "prompts.jsonl") -> list[dict]:
    """First `per_group` prompts of each (label, split) group, in file order."""
    rows = [json.loads(line) for line in (ROOT / "data" / file).read_text().splitlines()]
    if per_group is None:
        return rows
    seen, out = {}, []
    for r in rows:
        k = (r["label"], r["split"])
        if seen.get(k, 0) < per_group:
            seen[k] = seen.get(k, 0) + 1
            out.append(r)
    return out
