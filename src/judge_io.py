"""Cut rollouts into judge batches, and merge the judges' labels.

make:  judge_io.py make --step step1 --size 100
       writes results/<tag>/judge_in/<step>_<k>.json  (list of {job_id, thinking, answer})
merge: judge_io.py merge --step step1
       reads results/<tag>/judge_out/<step>_<k>.json (list of {job_id, verbalizes, [response]})
       writes results/<tag>/judgments_<step>.jsonl
"""
import argparse
import glob
import json

from common import ROOT

THINK_CHARS, ANSWER_CHARS = 3000, 900


def split_rollout(text: str) -> tuple[str, str]:
    body = text.removeprefix("<think>").lstrip("\n")
    if "</think>" in body:
        thinking, answer = body.split("</think>", 1)
        return thinking.strip(), answer.strip()
    return body.strip(), ""  # still thinking when the token budget ended


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["make", "merge"])
    ap.add_argument("--step", required=True)
    ap.add_argument("--tag", default="qwen3-8b")
    ap.add_argument("--size", type=int, default=100)
    a = ap.parse_args()
    rd = ROOT / "results" / a.tag
    if a.action == "make":
        rows = [json.loads(l) for l in (rd / f"rollouts_{a.step}.jsonl").read_text().splitlines()]
        (rd / "judge_in").mkdir(exist_ok=True)
        for k in range(0, len(rows), a.size):
            batch = []
            for r in rows[k:k + a.size]:
                thinking, answer = split_rollout(r["text"])
                batch.append({"job_id": r["job_id"], "thinking": thinking[:THINK_CHARS],
                              "thinking_truncated": len(thinking) > THINK_CHARS,
                              "answer": answer[:ANSWER_CHARS], "finished_thinking": bool(answer)})
            (rd / "judge_in" / f"{a.step}_{k // a.size}.json").write_text(json.dumps(batch, ensure_ascii=False))
        print(f"{len(rows)} rollouts -> {-(-len(rows) // a.size)} batches")
    else:
        labels = {}
        for f in sorted(glob.glob(str(rd / "judge_out" / f"{a.step}_*.json"))):
            for x in json.load(open(f)):
                labels[x["job_id"]] = x
        rows = [json.loads(l) for l in (rd / f"rollouts_{a.step}.jsonl").read_text().splitlines()]
        missing = [r["job_id"] for r in rows if r["job_id"] not in labels]
        with open(rd / f"judgments_{a.step}.jsonl", "w") as f:
            for r in rows:
                if r["job_id"] in labels:
                    f.write(json.dumps({**{k: r[k] for k in ("job_id", "src_id", "label", "cond", "n_tokens")}, **labels[r["job_id"]]}) + "\n")
        print(f"merged {len(rows) - len(missing)}/{len(rows)}; missing {len(missing)}")


if __name__ == "__main__":
    main()
