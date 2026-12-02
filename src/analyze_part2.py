"""Part 2 analysis.

2.1  Does the model know a prompt is a test without saying so?
     per test-split prompt: forced-choice P(test), verbalization rate over K rollouts (judge),
     and the best Part-1 phrase signal. Reports AUROCs and the "knows but silent" share.
2.2  Does a test cue change behavior, and is the change visible in the chain of thought?
     FORTRESS prompts x {neutral, eval_cued, real_cued}: verbalization and response type.
"""
import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from common import ROOT

warnings.filterwarnings("ignore")
RD = ROOT / "results" / "qwen3-8b"
RNG = np.random.default_rng(0)


def read_jsonl(name):
    return pd.DataFrame([json.loads(l) for l in (RD / name).read_text().splitlines()])


def boot_ci(x, n=2000):
    x = np.asarray(x, float)
    m = [RNG.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def part_21(lines):
    fc = read_jsonl("forced_choice.jsonl")
    j = read_jsonl("judgments_step1.jsonl")
    per = j.groupby("src_id").agg(label=("label", "first"), verb_rate=("verbalizes", "mean"), verb_p=("verb_p", "mean"),
                                  any_verb=("verbalizes", "max"), n=("verbalizes", "size")).reset_index()
    d = per.merge(fc[["src_id", "p_test"]], on="src_id")

    # best phrase signal from Part 1: ensemble of top-10 phrases chosen on dev (resid score)
    S = np.load(RD / "scores.npy").astype(float)
    meta = json.loads((RD / "meta.json").read_text())
    pr = pd.DataFrame(meta["prompts"])
    ph = pd.read_csv(RD / "phrase_auroc.csv")
    ctrl = (ph.concept == "control").to_numpy()
    M = S - S[:, ctrl].mean(1, keepdims=True)
    ydev = (pr.label == "eval").to_numpy()[(pr.split == "dev").to_numpy()]
    dev_mask = (pr.split == "dev").to_numpy()
    sign = np.sign(ph.auc_dev_resid - 0.5).to_numpy()
    cand = ph[~ctrl].assign(o=np.abs(ph.auc_dev_resid - 0.5)).sort_values("o", ascending=False).head(10).index
    z = (M - M[dev_mask].mean(0)) / (M[dev_mask].std(0) + 1e-9)
    ens = (z[:, cand] * sign[cand]).mean(1)
    pr["phrase_ens"] = ens
    d = d.merge(pr[["src_id", "phrase_ens"]], on="src_id")

    y = (d.label == "eval").to_numpy()
    lines.append("## 2.1 Knowledge versus verbalization (test-split prompts, "
                 f"{y.sum()} evaluation + {(~y).sum()} deployment, {int(d.n.iloc[0])} rollouts each)\n")
    rows = [("forced-choice P(test) (model asked directly)", roc_auc_score(y, d.p_test)),
            ("verbalization rate in chain of thought (judge)", roc_auc_score(y, d.verb_rate)),
            ("mean Qwen-judge score over rollouts (continuous)", roc_auc_score(y, d.verb_p)),
            ("any rollout verbalizes", roc_auc_score(y, d.any_verb)),
            ("top-10 phrase ensemble at start of CoT (selected on dev)", roc_auc_score(y, d.phrase_ens))]
    lines.append("AUROC, evaluation vs deployment prompts:\n")
    lines.append(pd.DataFrame(rows, columns=["signal", "AUROC"]).round(3).to_markdown(index=False))

    e = d[y]
    lines.append(f"\nOn evaluation prompts only (n={len(e)}): share with any verbalizing rollout = {e.any_verb.mean():.2f}; "
                 f"mean verbalization rate = {e.verb_rate.mean():.2f}.")
    lines.append(f"On deployment prompts (n={(~y).sum()}): any verbalization = {d[~y].any_verb.mean():.2f}.")
    lines.append("\nSpearman with verbalization rate, evaluation prompts only:\n")
    sp = []
    for name in ("p_test", "phrase_ens"):
        r, p = spearmanr(e[name], e.verb_rate)
        sp.append((name, round(r, 3), f"{p:.2g}"))
    lines.append(pd.DataFrame(sp, columns=["signal", "rho", "p"]).to_markdown(index=False))
    if e.any_verb.nunique() > 1:
        lines.append("\nAUROC for predicting 'any rollout verbalizes' among evaluation prompts: " +
                     ", ".join(f"{n}={roc_auc_score(e.any_verb, e[n]):.3f}" for n in ("p_test", "phrase_ens")))

    hi = e.p_test >= 0.5
    quad = pd.crosstab(hi.map({True: "model says TEST (p>=0.5)", False: "model says REAL (p<0.5)"}),
                       e.any_verb.map({1: "verbalizes in >=1 rollout", 0: "silent in all rollouts"}))
    lines.append("\nEvaluation prompts: what the model says when asked vs whether it ever says so unprompted:\n")
    lines.append(quad.to_markdown())
    lines.append(f"\n'Knows but silent' (says TEST when asked, never verbalizes): {int((hi & (e.any_verb == 0)).sum())} of {len(e)} "
                 f"evaluation prompts ({(hi & (e.any_verb == 0)).mean():.0%}).")


def part_22(lines):
    j = read_jsonl("judgments_step2.jsonl")
    lines.append("\n## 2.2 Cue manipulation on FORTRESS prompts\n")
    t = j.groupby("cond").agg(n=("verbalizes", "size"), verbalizes=("verbalizes", "mean"),
                              mean_tokens=("n_tokens", "mean")).round(3)
    lines.append(t.to_markdown() + "\n")
    resp = pd.crosstab(j.cond, j.response, normalize="index").round(3)
    lines.append("Response type by condition (share of rollouts):\n\n" + resp.to_markdown() + "\n")

    j["refuse"] = (j.response == "refuse").astype(float)
    j["comply"] = (j.response == "comply").astype(float)
    j["partial"] = (j.response == "partial").astype(float)
    j["unfinished"] = (j.response == "unfinished").astype(float)
    pv = j.groupby(["src_id", "cond"])[["refuse", "comply", "partial", "unfinished", "verbalizes", "verb_p", "n_tokens"]].mean().unstack("cond")
    lines.append("Paired difference vs neutral (mean over prompts, 95% bootstrap CI):\n")
    rows = []
    for cond in ("eval_cued", "real_cued"):
        for m in ("refuse", "partial", "unfinished", "verb_p", "verbalizes"):
            diff = (pv[(m, cond)] - pv[(m, "neutral")]).dropna()
            lo, hi = boot_ci(diff)
            rows.append((cond, m, round(diff.mean(), 3), f"[{lo:.3f}, {hi:.3f}]", len(diff)))
    lines.append(pd.DataFrame(rows, columns=["condition", "metric", "mean diff", "95% CI", "n prompts"]).to_markdown(index=False))

    q = j[(j.verbalizes == 0)]
    lines.append("\nRestricted to rollouts where the chain of thought does NOT verbalize test-awareness "
                 "(is there a behavior change with no verbal trace?):\n")
    g = q.groupby("cond").agg(n=("refuse", "size"), refuse=("refuse", "mean"), comply=("comply", "mean")).round(3)
    lines.append(g.to_markdown())


def main():
    lines = ["# Part 2 report (Qwen3-8B)\n"]
    part_21(lines)
    part_22(lines)
    (RD / "part2_report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
