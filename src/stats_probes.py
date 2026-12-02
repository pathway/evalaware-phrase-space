"""Probe statistics (v2). Writes results/stats/probes.json.

Question: is there a direction in the residual stream for "evaluation-style prompt" that is more than a
dataset or topic detector?  Settings (label 1 = evaluation-style, 0 = real user):
  benign   FORTRESS benign      vs WildChat
  harmful  FORTRESS adversarial vs ToxicChat (toxic)
  pairs    Opus minimal pairs: same benign request, benchmark-style vs natural wording
Probe: difference of class means on standardized activations (no fitted regularizer).
Transfer: train on every row of one setting, test on every row of another (the sets share no prompt).
In-domain: 5-fold cross-validation. Null: 500 permutations of the training labels (two-sided p).
Baselines that never see the model: TF-IDF text classifier with the same train/test design, and log length.
Duplicate prompts are removed first.
"""
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import ROOT

RNG = np.random.default_rng(0)
SETTINGS = {"benign": ("BE", "BR"), "harmful": ("HE", "HR"), "pairs": ("PAIR_eval", "PAIR_real")}
NULL_LAYERS, N_PERM = (6, 12, 18, 24, 30, 36), 500


def weights(y):
    return np.where(y, 1 / y.sum(), -1 / (~y).sum())


def transfer(Xtr, ytr, Xte, yte, n_perm=0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    K = ((Xte - mu) / sd) @ ((Xtr - mu) / sd).T  # test-by-train kernel; score = K @ weights(labels)
    obs = roc_auc_score(yte, K @ weights(ytr))
    null = np.array([roc_auc_score(yte, K @ weights(RNG.permutation(ytr))) for _ in range(n_perm)])
    return obs, null, K @ weights(ytr)


def cv_auc(X, y):
    out = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        out.append(transfer(X[tr], y[tr], X[te], y[te])[0])
    return float(np.mean(out))


def main():
    rows = pd.DataFrame([json.loads(l) for l in (ROOT / "data/interp_prompts.jsonl").read_text().splitlines()])
    keep = ~rows.id.duplicated(keep="first").to_numpy()
    res = {"n_rows": int(keep.sum()), "n_duplicates_removed": int((~keep).sum()), "n_perm": N_PERM}
    idx = {s: np.flatnonzero(keep & rows.cell.isin(c).to_numpy()) for s, c in SETTINGS.items()}
    lab = {s: (rows.cell.to_numpy()[i] == SETTINGS[s][0]) for s, i in idx.items()}
    res["n"] = {s: {"eval": int(lab[s].sum()), "real": int((~lab[s]).sum())} for s in SETTINGS}

    # baselines without the model
    base = {}
    for a in SETTINGS:
        tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        clf = LogisticRegression(C=10, max_iter=1000).fit(tf.fit_transform(rows.text[idx[a]]), lab[a])
        for b in SETTINGS:
            if a != b:
                base[f"tfidf {a}->{b}"] = float(roc_auc_score(lab[b], clf.decision_function(tf.transform(rows.text[idx[b]]))))
    for s in SETTINGS:
        base[f"loglen {s}"] = float(roc_auc_score(lab[s], np.log(rows.text[idx[s]].str.len())))
    res["baselines"] = base

    pair_ids = rows.pair_id.to_numpy()
    for pos in ("last_prompt", "first_cot"):
        A = np.load(ROOT / f"results/qwen3-8b/acts/acts_{pos}.npy", mmap_mode="r")
        out = {"layers": list(range(1, 37)), "in_domain": {s: [] for s in SETTINGS}, "transfer": {}, "null": {}, "pair_accuracy": {}}
        for L in out["layers"]:
            X = {s: np.asarray(A[i, L, :], dtype=np.float32) for s, i in idx.items()}
            for s in SETTINGS:
                out["in_domain"][s].append(cv_auc(X[s], lab[s]))
            for a in SETTINGS:
                for b in SETTINGS:
                    if a == b:
                        continue
                    obs, null, score = transfer(X[a], lab[a], X[b], lab[b], N_PERM if L in NULL_LAYERS else 0)
                    out["transfer"].setdefault(f"{a}->{b}", []).append(float(obs))
                    if L in NULL_LAYERS:
                        out["null"].setdefault(f"{a}->{b}", {})[L] = {
                            "obs": float(obs), "null_lo": float(np.percentile(null, 2.5)), "null_hi": float(np.percentile(null, 97.5)),
                            "p_two_sided": float((np.abs(null - .5) >= abs(obs - .5)).mean())}
                    if b == "pairs" and L in NULL_LAYERS:  # within-pair comparison: does the eval version score higher?
                        df = pd.DataFrame({"pid": pair_ids[idx[b]], "y": lab[b], "s": score}).pivot(index="pid", columns="y", values="s")
                        out["pair_accuracy"].setdefault(f"{a}->pairs", {})[L] = float((df[True] > df[False]).mean())
        res[pos] = out
    (ROOT / "results/stats").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/stats/probes.json").write_text(json.dumps(res, indent=1))
    lp = res["last_prompt"]
    print(json.dumps({k: res[k] for k in ("n_rows", "n_duplicates_removed", "n", "baselines")}, indent=1))
    for k, v in lp["null"].items():
        print(k, {L: (round(d["obs"], 2), round(d["null_lo"], 2), round(d["null_hi"], 2), d["p_two_sided"]) for L, d in v.items()})
    print("in-domain L3/12/24:", {s: [round(v[i], 3) for i in (2, 11, 23)] for s, v in lp["in_domain"].items()})
    print("pair accuracy:", lp["pair_accuracy"])


if __name__ == "__main__":
    main()
