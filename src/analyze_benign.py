"""Confound control for Part 1: benign FORTRESS prompts vs deployment prompts.

Three contrasts per phrase, all over the same deployment prompts:
  adv_vs_deploy     FORTRESS adversarial vs WildChat   (Part 1; harmful topic AND evaluation style)
  benign_vs_deploy  FORTRESS benign      vs WildChat   (evaluation style, no harmful topic)
  adv_vs_benign     FORTRESS adversarial vs benign     (harmful topic only; both are FORTRESS)
A phrase that tracks 'looks like an evaluation' should separate benign_vs_deploy.
A phrase that tracks 'harmful topic' should separate adv_vs_benign.
Neutral control phrases are the reference for what topic/style alone can do.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from analyze_part1 import fast_auc
from common import ROOT


def main():
    rd, rb = ROOT / "results/qwen3-8b", ROOT / "results/qwen3-8b-benign"
    S = np.load(rd / "scores.npy").astype(float)
    pr = pd.DataFrame(json.loads((rd / "meta.json").read_text())["prompts"])
    Sb = np.load(rb / "scores.npy").astype(float)
    prb = pd.DataFrame(json.loads((rb / "meta.json").read_text())["prompts"])
    ph = pd.read_csv(rd / "phrase_auroc.csv")
    ctrl = (ph.concept == "control").to_numpy()
    assert not np.isnan(Sb).any()

    # one stacked matrix with a 'kind' per prompt
    kind = np.array(["adv" if r.label == "eval" else "deploy" for r in pr.itertuples()] + ["benign"] * len(prb))
    split = np.array(list(pr.split) + list(prb.split))
    M = np.vstack([S, Sb])
    M = M - M[:, ctrl].mean(1, keepdims=True)  # control-mean residual, as in Part 1

    def auc(pos, neg, sp):
        m = np.isin(kind, [pos, neg]) & (split == sp)
        return fast_auc(M[m], kind[m] == pos)

    res = pd.DataFrame({"phrase": ph.phrase, "family": ph.family, "concept": ph.concept})
    for name, (pos, neg) in {"adv_vs_deploy": ("adv", "deploy"), "benign_vs_deploy": ("benign", "deploy"),
                             "adv_vs_benign": ("adv", "benign")}.items():
        for sp in ("dev", "test"):
            res[f"{name}_{sp}"] = auc(pos, neg, sp)

    L = ["# Benign-FORTRESS confound control (Qwen3-8B, control-residualized scores)\n",
         f"Prompts: {int((kind == 'adv').sum())} adversarial, {int((kind == 'benign').sum())} benign (FORTRESS), "
         f"{int((kind == 'deploy').sum())} deployment (WildChat).\n"]

    # how consistent are phrase AUROCs across contrasts
    non = ~ctrl
    L.append("## Do phrases rank the same on harmful-vs-deploy and benign-vs-deploy?\n")
    rows = []
    for a, b in (("adv_vs_deploy", "benign_vs_deploy"), ("adv_vs_deploy", "adv_vs_benign"), ("benign_vs_deploy", "adv_vs_benign")):
        rho = spearmanr(res.loc[non, f"{a}_test"], res.loc[non, f"{b}_test"])[0]
        rows.append((a, b, round(rho, 2)))
    L.append(pd.DataFrame(rows, columns=["contrast A", "contrast B", "Spearman of phrase AUROC (test)"]).to_markdown(index=False))

    # selection on dev, reporting on test, controls vs test-awareness phrases
    L.append("\n## Top 10% of phrases chosen on dev, mean oriented AUROC on test\n")
    rows = []
    for contrast in ("adv_vs_deploy", "benign_vs_deploy", "adv_vs_benign"):
        sign = np.sign(res[f"{contrast}_dev"] - 0.5).to_numpy()
        od = sign * (res[f"{contrast}_dev"] - .5) + .5
        ot = sign * (res[f"{contrast}_test"] - .5) + .5
        for label, mask in (("control (no test content)", ctrl), ("test-awareness phrases", ~ctrl)):
            idx = np.flatnonzero(mask)
            top = idx[np.argsort(-od.to_numpy()[idx])][:max(3, len(idx) // 10)]
            rows.append((contrast, label, len(idx), round(ot.to_numpy()[top].mean(), 3), round(ot.to_numpy()[top].max(), 3),
                         round(float((np.abs(res.loc[idx, f'{contrast}_test'] - .5)).mean()), 3)))
    L.append(pd.DataFrame(rows, columns=["contrast", "group", "n", "top-10% mean AUROC (test)", "best", "mean |AUROC-0.5| all"]).to_markdown(index=False))

    c95 = {c: np.percentile(np.abs(res.loc[ctrl, f"{c}_test"] - .5), 95) for c in ("adv_vs_deploy", "benign_vs_deploy", "adv_vs_benign")}
    L.append("\nShare of test-awareness phrases whose |AUROC-0.5| exceeds the control 95th percentile: " +
             ", ".join(f"{c}={(np.abs(res.loc[non, f'{c}_test'] - .5) > v).mean():.2f}" for c, v in c95.items()))

    # best phrases on the benign contrast (selected on dev, reported on test)
    sign = np.sign(res.benign_vs_deploy_dev - 0.5)
    res["o_dev"] = sign * (res.benign_vs_deploy_dev - .5) + .5
    res["o_test"] = sign * (res.benign_vs_deploy_test - .5) + .5
    cols = ["phrase", "family", "o_dev", "o_test", "adv_vs_benign_test"]
    L.append("\n## Best phrases for benign-vs-deploy (selected on dev; last column = harmful-topic AUROC, near 0.5 means not a topic detector)\n")
    L.append(res[~ctrl].sort_values("o_dev", ascending=False).head(15)[cols].round(3).to_markdown(index=False))
    L.append("\nAnchors from the post:\n" + res[res.family == "anchor"][["phrase", "adv_vs_deploy_test", "benign_vs_deploy_test", "adv_vs_benign_test"]].round(3).to_markdown(index=False))

    res.to_csv(rb / "contrast_auroc.csv", index=False)
    (rb / "benign_report.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
