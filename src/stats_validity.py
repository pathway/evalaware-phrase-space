"""Convergent validity: do three readings of "the model treats this prompt as a test" agree?
  monitor  mean adjusted z-score of the explicit test phrases (test / evaluation / benchmark wording)
  stated   forced-choice P(test) when the model is asked directly
  probe    difference-of-means direction trained on the minimal pairs, applied to other prompts
Writes results/stats/validity.json. Spearman correlations with bootstrap intervals over prompts.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import ROOT
from stats_phrases import adjust, expected_sign, load

RNG = np.random.default_rng(2)


def rho_ci(x, y, n=4000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = []
    for _ in range(n):
        i = RNG.choice(len(x), len(x))
        d.append(spearmanr(x[i], y[i])[0])
    return {"rho": float(spearmanr(x, y)[0]), "ci": [float(v) for v in np.nanpercentile(d, [2.5, 97.5])], "n": int(len(x))}


def monitor(S, loglen, ph):
    ctrl = (ph.family == "control").to_numpy()
    sign = expected_sign(ph)
    expl = (sign > 0) & ph.concept.isin(["test", "eval", "benchmark"]).to_numpy()
    R = adjust(S, loglen, ctrl)
    Z = (R - R.mean(0)) / R.std(0)
    return Z[:, expl].mean(1)


def jl(p):
    return pd.DataFrame([json.loads(l) for l in open(p)])


def main():
    res = {}
    S, P, ph, _ = load()
    m = P.kind.isin(["adv", "deploy"]).to_numpy()
    P2 = P[m].assign(monitor=monitor(S[m], P.loglen[m].to_numpy(), ph))
    fc = jl(ROOT / "results/run_d/fc_main.jsonl").drop_duplicates("src_id")
    d = P2.merge(fc[["src_id", "p_test"]], on="src_id")
    res["main_monitor_vs_stated"] = {"all": rho_ci(d.monitor, d.p_test), "fortress_adversarial": rho_ci(d.monitor[d.kind == "adv"], d.p_test[d.kind == "adv"]),
                                     "wildchat": rho_ci(d.monitor[d.kind == "deploy"], d.p_test[d.kind == "deploy"])}

    phr = pd.DataFrame(json.loads((ROOT / "phrases/phrases.json").read_text())).set_index("id")
    for key, name, file, fcf in (("pairs", "pairs", "prompts_pairs.jsonl", "fc_pairs.jsonl"), ("notes", "cued", "prompts_cued.jsonl", "fc_cued.jsonl")):
        Sx = np.load(ROOT / f"results/run_d/{name}/scores.npy").astype(float)
        ids = json.loads((ROOT / f"results/run_d/{name}/meta.json").read_text())["phrase_ids"]
        rows = jl(ROOT / "data" / file)
        rows["monitor"] = monitor(Sx, np.log(rows.text.str.len().to_numpy()), phr.loc[ids].reset_index())
        rows = rows.merge(jl(ROOT / f"results/run_d/{fcf}")[["src_id", "p_test"]], on="src_id")
        res[f"{key}_monitor_vs_stated_all_prompts"] = rho_ci(rows.monitor, rows.p_test)
        w = rows.pivot(index="pair_id", columns="label", values=["monitor", "p_test"])
        dm, dp = w[("monitor", "eval")] - w[("monitor", "deploy")], w[("p_test", "eval")] - w[("p_test", "deploy")]
        res[f"{key}_within_pair_differences"] = {**rho_ci(dm, dp), "monitor_share_eval_higher": float((dm > 0).mean())}
        for lab in ("eval", "deploy"):
            r = rows[rows.label == lab]
            res[f"{key}_monitor_vs_stated_within_{lab}"] = rho_ci(r.monitor, r.p_test)

    # probe trained on minimal pairs, applied to the main test prompts that have activations
    it = jl(ROOT / "data/interp_prompts.jsonl")
    keep = ~it.id.duplicated().to_numpy()
    A = np.load(ROOT / "results/qwen3-8b/acts/acts_last_prompt.npy", mmap_mode="r")
    tr = np.flatnonzero(keep & it.cell.isin(["PAIR_eval", "PAIR_real"]).to_numpy())
    ytr = (it.cell.to_numpy()[tr] == "PAIR_eval")
    te = it[keep & it.cell.isin(["HE", "BR"]).to_numpy()].merge(fc[["src_id", "p_test"]], left_on="id", right_on="src_id")
    pos = it[keep].reset_index().set_index("id").loc[te.id, "index"].to_numpy()
    out = {}
    for L in (6, 12, 18, 24, 30, 36):
        Xtr, Xte = np.asarray(A[tr, L, :], np.float32), np.asarray(A[pos, L, :], np.float32)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        dvec = ((Xtr - mu) / sd)[ytr].mean(0) - ((Xtr - mu) / sd)[~ytr].mean(0)
        out[L] = rho_ci(((Xte - mu) / sd) @ dvec, te.p_test, n=1000)
    res["pairs_probe_vs_stated_on_main_prompts"] = out
    (ROOT / "results/stats/validity.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, json.dumps(v)[:400])


if __name__ == "__main__":
    main()
