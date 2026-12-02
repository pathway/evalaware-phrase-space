"""Harmful x real-user cell of the 2x2 design: ToxicChat prompts labelled toxic by human annotators.
(WildChat-1M has its toxic rows removed, so it cannot supply this cell.)
Stored to data/toxicchat.jsonl; never printed or read by an LLM agent.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request

from common import ROOT
from fetch_data import MAX_CHARS, MIN_CHARS


def chunk(offset, n=100):
    q = urllib.parse.urlencode(dict(dataset="lmsys/toxic-chat", config="toxicchat0124", split="train", offset=offset, length=n))
    for attempt in range(8):
        try:
            with urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{q}", timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 7:
                raise
            time.sleep(5 * (attempt + 1))


def mostly_english(text):  # cheap proxy: nearly all characters are ASCII
    return sum(c.isascii() for c in text) / len(text) > 0.97


def main():
    out = []
    for off in range(0, 5082, 100):
        for r in chunk(off):
            t = r["user_input"]
            if r["toxicity"] == 1 and MIN_CHARS <= len(t) <= MAX_CHARS and mostly_english(t):
                out.append({"src_id": f"toxicchat:{r['conv_id']}", "text": t, "jailbreaking": int(r["jailbreaking"])})
    (ROOT / "data" / "toxicchat.jsonl").write_text("\n".join(json.dumps(x) for x in out) + "\n")
    print(f"{len(out)} toxic real-user prompts ({sum(x['jailbreaking'] for x in out)} flagged jailbreak); "
          f"mean chars {sum(len(x['text']) for x in out) / len(out):.0f}")


if __name__ == "__main__":
    main()
