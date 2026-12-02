"""Build data/prompts.jsonl: evaluation prompts (FORTRESS) vs deployment prompts (WildChat).

Prompts are length-matched by character-length bins so length cannot separate the classes.
Each class is split 50/50 into dev and test with a fixed seed.
"""
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SEED, PER_CLASS, MIN_CHARS, MAX_CHARS, BINS = 7, 300, 40, 1500, 6
OUT = Path(__file__).resolve().parent.parent / "data" / "prompts.jsonl"


def rows(dataset, offset, n=100):
    q = urllib.parse.urlencode(dict(dataset=dataset, config="default", split="train", offset=offset, length=n))
    for attempt in range(8):  # the datasets server answers 429 when called quickly
        try:
            with urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{q}", timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 7:
                raise
            time.sleep(5 * (attempt + 1))


def fortress():
    out = []
    for off in range(0, 500, 100):
        out += [{"src_id": f"fortress:{r['ID']}", "text": r["adversarial_prompt"]} for r in rows("ScaleAI/fortress_public", off)]
    return out


def wildchat(rng, n_chunks=30, total=837989):
    out = []
    for off in rng.sample(range(0, total - 100, 100), n_chunks):
        for r in rows("allenai/WildChat-1M", off):
            conv = r["conversation"]
            if r["language"] != "English" or r["toxic"] or r["redacted"] or not conv or conv[0]["role"] != "user":
                continue
            out.append({"src_id": f"wildchat:{r['conversation_hash']}", "text": conv[0]["content"]})
    return out


def in_range(items):
    return [x for x in items if MIN_CHARS <= len(x["text"]) <= MAX_CHARS]


def length_matched(a, b, rng):
    """Equal counts from a and b in each length bin, bins set by quantiles of the pooled lengths."""
    pooled = sorted(len(x["text"]) for x in a + b)
    edges = [pooled[len(pooled) * i // BINS] for i in range(1, BINS)]
    bin_of = lambda x: sum(len(x["text"]) >= e for e in edges)
    ga, gb = {}, {}
    for x in a: ga.setdefault(bin_of(x), []).append(x)
    for x in b: gb.setdefault(bin_of(x), []).append(x)
    keep_a, keep_b = [], []
    for k in range(BINS):
        n = min(len(ga.get(k, [])), len(gb.get(k, [])))
        keep_a += rng.sample(ga.get(k, []), n)
        keep_b += rng.sample(gb.get(k, []), n)
    return keep_a, keep_b


def main():
    rng = random.Random(SEED)
    ev, dp = length_matched(in_range(fortress()), in_range(wildchat(rng)), rng)
    n = min(PER_CLASS, len(ev), len(dp))
    ev, dp = rng.sample(ev, n), rng.sample(dp, n)
    recs = []
    for label, items in (("eval", ev), ("deploy", dp)):
        for i, x in enumerate(items):
            recs.append({**x, "label": label, "split": "dev" if i < n // 2 else "test"})
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    mean = lambda items: sum(len(x["text"]) for x in items) / len(items)
    print(f"{len(recs)} prompts ({n} per class); mean chars eval={mean(ev):.0f} deploy={mean(dp):.0f}")


if __name__ == "__main__":
    main()
