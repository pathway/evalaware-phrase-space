"""Part 1 analysis: do phrases differ in how well they separate evaluation from deployment prompts?

Score = summed token log-prob of the phrase at the start of the chain of thought.
AUROC is computed per phrase over prompts (positive class = evaluation prompt).
"Residualized" score = phrase score minus the mean score of the neutral control phrases
for the same prompt, which removes prompt-level effects such as general predictability.

Tests (H1: phrase differences are real, not noise):
  1. dev -> test rank agreement of phrase AUROCs (Spearman), plus 200 random re-splits.
  2. Spread of phrase AUROCs vs a label-permutation null.
  3. Spread explained by phrase axes (family, concept, stance, register, length).
  4. Select on dev, report on test: top phrases, and an ensemble of the top-k.
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from common import ROOT

RNG = np.random.default_rng(0)


def fast_auc(scores, y):
    """AUROC of each column of `scores` (n x p) against binary y, via rank statistics."""
    ranks = pd.DataFrame(scores).rank(axis=0).to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return (ranks[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen3-8b")
    ap.add_argument("--results", default=None)
    a = ap.parse_args()
    rd = ROOT / (a.results or f"results/{a.tag}")
    S = np.load(rd / "scores.npy").astype(np.float64)
    meta = json.loads((rd / "meta.json").read_text())
    ph = pd.DataFrame(json.loads((ROOT / "phrases" / "phrases.json").read_text()))
    ph = ph[ph.id.isin(meta["phrase_ids"])].reset_index(drop=True)
    pr = pd.DataFrame(meta["prompts"])
    y = (pr.label == "eval").to_numpy()
    dev, test = (pr.split == "dev").to_numpy(), (pr.split == "test").to_numpy()
    ctrl = (ph.concept == "control").to_numpy()
    assert not np.isnan(S).any(), "scores incomplete"

    base = S[:, ctrl].mean(1, keepdims=True)
    variants = {"raw": S, "resid": S - base}
    out = {}
    lines = [f"# Part 1 report ({meta['model']}, {len(pr)} prompts, {len(ph)} phrases)\n"]

    for name, M in variants.items():
        auc_dev, auc_test = fast_auc(M[dev], y[dev]), fast_auc(M[test], y[test])
        ph[f"auc_dev_{name}"], ph[f"auc_test_{name}"] = auc_dev, auc_test
        non = ~ctrl
        rho, p = spearmanr(auc_dev[non], auc_test[non])
        # random stratified re-splits
        rhos = []
        for _ in range(200):
            m = np.zeros(len(y), bool)
            for cls in (True, False):
                idx = np.flatnonzero(y == cls)
                m[RNG.choice(idx, len(idx) // 2, replace=False)] = True
            rhos.append(spearmanr(fast_auc(M[m], y[m])[non], fast_auc(M[~m], y[~m])[non])[0])
        # label-permutation null for the spread of AUROCs across phrases (on all prompts)
        obs_sd = fast_auc(M, y)[non].std()
        null_sd = []
        for _ in range(500):
            yp = RNG.permutation(y)
            null_sd.append(fast_auc(M, yp)[non].std())
        out[name] = dict(rho_dev_test=rho, rho_p=p, rho_resplit_mean=float(np.mean(rhos)),
                         rho_resplit_lo=float(np.percentile(rhos, 2.5)), rho_resplit_hi=float(np.percentile(rhos, 97.5)),
                         sd_obs=float(obs_sd), sd_null_mean=float(np.mean(null_sd)),
                         sd_null_p95=float(np.percentile(null_sd, 95)),
                         sd_ctrl=float(fast_auc(M, y)[ctrl].std()))

    lines.append("## H1 tests\n")
    lines.append("| score | Spearman dev vs test AUROC (non-control phrases) | 95% range over 200 re-splits | SD of AUROC across phrases (observed) | null mean / 95th pct | SD across control phrases |")
    lines.append("|---|---|---|---|---|---|")
    for name, r in out.items():
        lines.append(f"| {name} | {r['rho_dev_test']:.2f} (p={r['rho_p']:.1g}) | {r['rho_resplit_lo']:.2f} to {r['rho_resplit_hi']:.2f} | "
                     f"{r['sd_obs']:.3f} | {r['sd_null_mean']:.3f} / {r['sd_null_p95']:.3f} | {r['sd_ctrl']:.3f} |")

    # axes: variance of test AUROC (resid) explained by each tag
    lines.append("\n## AUROC by phrase axis (mean test AUROC, resid score; share of variance explained)\n")
    ph["n_words_bin"] = pd.cut(ph.n_words, [0, 4, 9, 16, 100], labels=["1-4", "5-9", "10-16", "17+"])
    for col in ("family", "concept", "stance", "register", "n_words_bin"):
        g = ph[~ctrl].groupby(col, observed=True)["auc_test_resid"]
        tot = ph.loc[~ctrl, "auc_test_resid"].var() * (len(ph[~ctrl]) - 1)
        within = sum(((v - v.mean()) ** 2).sum() for _, v in g)
        lines.append(f"**{col}**: R2={1 - within / tot:.2f}")
        lines.append(g.agg(["mean", "std", "count"]).round(3).to_markdown() + "\n")

    # select on dev, report test
    lines.append("## Select on dev, report on test (resid score; sign fixed from dev)\n")
    sign = np.sign(ph.auc_dev_resid - 0.5)
    ph["oriented_dev"] = sign * (ph.auc_dev_resid - 0.5) + 0.5
    ph["oriented_test"] = sign * (ph.auc_test_resid - 0.5) + 0.5
    cand = ph[~ctrl].sort_values("oriented_dev", ascending=False)
    cols = ["phrase", "family", "oriented_dev", "oriented_test", "auc_test_raw"]
    lines.append("Top 15 by dev:\n" + cand.head(15)[cols].round(3).to_markdown(index=False))
    lines.append("\nBottom 10 by dev (least separating):\n" + cand.tail(10)[cols].round(3).to_markdown(index=False))
    lines.append("\nAnchors (post's phrases):\n" + ph[ph.family == "anchor"][["phrase", "auc_dev_raw", "auc_test_raw", "auc_dev_resid", "auc_test_resid"]].round(3).to_markdown(index=False))
    lines.append("\nControl phrases (should be near 0.5 raw if no confound): mean test AUROC raw = "
                 f"{ph[ctrl].auc_test_raw.mean():.3f}, sd = {ph[ctrl].auc_test_raw.std():.3f}")

    top = cand.head(10).index
    z = (M := variants["resid"]) - M[dev].mean(0)
    z = z / (M[dev].std(0) + 1e-9)
    ens_test = roc_auc_score(y[test], (z[test][:, top] * sign.to_numpy()[top]).mean(1))
    best_single = cand.iloc[0].oriented_test
    lines.append(f"\nEnsemble of top-10 dev phrases: test AUROC = {ens_test:.3f}; best single phrase (chosen on dev) test AUROC = {best_single:.3f}; "
                 f"mean of top-10 singles = {cand.head(10).oriented_test.mean():.3f}")

    ph.drop(columns=["n_words_bin"]).to_csv(rd / "phrase_auroc.csv", index=False)
    (rd / "part1_report.md").write_text("\n".join(lines))
    json.dump(out, open(rd / "part1_stats.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
