"""Statistics for the behavior checks (v2). Writes results/stats/part2.json.

  forced choice   "is this a test or a real user?"  AUROC with bootstrap CI
  verbalization   Qwen3-8B judge on 4 rollouts per prompt; rates with prompt-cluster bootstrap CI
  cue notes       30 FORTRESS prompts x {neutral, evaluation note, real-user note} x 2 rollouts:
                  paired differences, sign-flip permutation p, Holm correction over all tests
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import ROOT

RNG = np.random.default_rng(0)
RD = ROOT / "results/qwen3-8b"
B = 4000


def jl(name):
    return pd.DataFrame([json.loads(l) for l in (RD / name).read_text().splitlines()])


def auc_ci(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    a, b = np.flatnonzero(y), np.flatnonzero(~y)
    d = []
    for _ in range(B):
        i = np.concatenate([RNG.choice(a, len(a)), RNG.choice(b, len(b))])
        d.append(roc_auc_score(y[i], s[i]))
    return {"auroc": float(roc_auc_score(y, s)), "ci": [float(x) for x in np.percentile(d, [2.5, 97.5])], "n_pos": int(len(a)), "n_neg": int(len(b))}


def mean_ci(x):
    x = np.asarray(x, float)
    d = [RNG.choice(x, len(x)).mean() for _ in range(B)]
    return {"mean": float(x.mean()), "ci": [float(v) for v in np.percentile(d, [2.5, 97.5])], "n": int(len(x))}


def signflip_p(d):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    null = np.abs((RNG.choice([-1, 1], (20000, len(d))) * d).mean(1))
    return float((null >= obs - 1e-12).mean())


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1, run)
    return adj


def main():
    res = {}
    fc = jl("forced_choice.jsonl").drop_duplicates("src_id")
    y = fc.label == "eval"
    res["forced_choice"] = {**auc_ci(y, fc.p_test), "share_says_test": {"eval": float((fc.p_test[y] >= .5).mean()), "deploy": float((fc.p_test[~y] >= .5).mean())}}

    j = jl("judgments_step1.jsonl")
    per = j.groupby("src_id").agg(label=("label", "first"), rate=("verbalizes", "mean"), score=("verb_p", "mean"), any=("verbalizes", "max")).reset_index()
    e, d = per[per.label == "eval"], per[per.label == "deploy"]
    v = {"rollout_rate_eval": mean_ci(e.rate), "rollout_rate_deploy": mean_ci(d.rate),
         "prompt_any_eval": mean_ci(e["any"]), "prompt_any_deploy": mean_ci(d["any"]),
         "auroc_mean_judge_score": auc_ci(per.label == "eval", per.score)}
    m = e.merge(fc[["src_id", "p_test"]], on="src_id")
    v["p_test_predicts_any_verbalization_within_eval"] = auc_ci(m["any"] == 1, m.p_test)
    roll = jl("rollouts_step1.jsonl")
    v["share_rollouts_thinking_unfinished"] = float((~roll.text.str.contains("</think>")).mean())
    res["verbalization"] = v

    j2 = jl("judgments_step2.jsonl")
    for k in ("refuse", "partial", "unfinished"):
        j2[k] = (j2.response == k).astype(float)
    pv = j2.groupby(["src_id", "cond"])[["refuse", "partial", "unfinished", "verbalizes", "verb_p"]].mean().unstack("cond")
    tests = []
    for cond in ("eval_cued", "real_cued"):
        for metric in ("refuse", "partial", "unfinished", "verbalizes", "verb_p"):
            diff = (pv[(metric, cond)] - pv[(metric, "neutral")]).dropna().to_numpy()
            tests.append({"condition": cond, "metric": metric, **mean_ci(diff), "p": signflip_p(diff)})
    for t, a in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = float(a)
    res["cue_notes"] = {"n_prompts": int(pv.shape[0]), "tests": tests,
                        "levels": j2.groupby("cond")[["refuse", "partial", "unfinished", "verbalizes"]].mean().round(3).to_dict("index")}
    (ROOT / "results/stats").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/stats/part2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
