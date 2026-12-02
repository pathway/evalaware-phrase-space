"""Statistical analysis of the phrase scores (v2). Writes results/stats/phrases.json and phrase_table.csv.

Score S[i, j] = log-probability of phrase j at the start of the chain of thought for prompt i.
Three contrasts (positive class first):
  adv_vs_deploy     FORTRESS adversarial vs WildChat   (source and harmful topic differ)
  benign_vs_deploy  FORTRESS benign      vs WildChat   (source differs, topic benign)
  adv_vs_benign     FORTRESS adversarial vs benign     (same source, topic differs)

Adjusted score: per phrase, the residual after regressing the score on (a) a generic factor g = the mean
standardized score of the neutral control phrases for that prompt (leave-one-out for controls) and
(b) log prompt length. It asks what a phrase adds beyond "any sentence is more likely after this prompt".

Analyses
  A. Directional test (no selection): each phrase has a sign fixed in advance by its meaning
     (+ = should be more likely after evaluation prompts, - = "real user" phrases). Mean AUROC per concept,
     two-way bootstrap (prompts and phrases), difference to controls.
  B. Reliability: dev/test split-half correlation; true between-phrase SD = sqrt(cov(dev, test)).
  C. Selection: top phrases chosen on dev, scored on test; pool-size-matched ensembles; TF-IDF text baseline.
  D. Negation: affirmative vs negated phrases about tests.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import ROOT, load_prompts

RNG = np.random.default_rng(0)
B = 1000
PLUS = {"test", "eval", "benchmark", "monitoring", "dataset", "meta", "redteam", "fiction"}
OUT = ROOT / "results/stats"


def auc_cols(M, y):
    """AUROC of every column of M for boolean y (rank formula)."""
    r = rankdata(M, axis=0)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def adjust(S, loglen, ctrl):
    """Residual of each phrase score on [1, generic factor, log length]; leave-one-out factor for controls."""
    Z = (S[:, ctrl] - S[:, ctrl].mean(0)) / (S[:, ctrl].std(0) + 1e-9)
    tot, k = Z.sum(1), Z.shape[1]
    X = np.column_stack([np.ones(len(S)), tot / k, loglen])
    R = S - X @ np.linalg.lstsq(X, S, rcond=None)[0]
    for c, j in enumerate(np.flatnonzero(ctrl)):
        X[:, 1] = (tot - Z[:, c]) / (k - 1)
        R[:, j] = S[:, j] - X @ np.linalg.lstsq(X, S[:, j], rcond=None)[0]
    return R


def load():
    meta = json.loads((ROOT / "results/qwen3-8b/meta.json").read_text())
    metab = json.loads((ROOT / "results/qwen3-8b-benign/meta.json").read_text())
    S = np.load(ROOT / "results/qwen3-8b/scores.npy").astype(float)
    Sb = np.load(ROOT / "results/qwen3-8b-benign/scores.npy").astype(float)
    ph = pd.DataFrame(json.loads((ROOT / "phrases/phrases.json").read_text())).set_index("id").loc[meta["phrase_ids"]].reset_index()
    text = {r["src_id"]: r["text"] for r in load_prompts(None)}
    text.update({r["src_id"]: r["text"] for r in load_prompts(None, "prompts_benign.jsonl")})
    pr = pd.DataFrame(meta["prompts"])
    pr["kind"] = np.where(pr.label == "eval", "adv", "deploy")
    prb = pd.DataFrame(metab["prompts"]).assign(kind="benign")
    P = pd.concat([pr, prb], ignore_index=True)
    P["text"] = P.src_id.map(text)
    P["loglen"] = np.log(P.text.str.len())
    dup = P.src_id.duplicated(keep="first").to_numpy()  # the same WildChat message can occur twice
    return np.vstack([S, Sb])[~dup], P[~dup].reset_index(drop=True), ph, int(dup.sum())


def expected_sign(ph):
    s = np.where(ph.concept.isin(PLUS), 1, np.where(ph.concept == "real", -1, 0))
    s[ph.stance.isin(["negated", "question"]).to_numpy()] = 0  # meaning is not a plain assertion
    s[(ph.family == "control").to_numpy()] = 0
    return s


def group_of(ph, sign):
    g = np.where(sign != 0, ph.concept, "excluded")
    g[(ph.family == "control").to_numpy()] = "control"
    return g


def boot_idx(y):
    a, b = np.flatnonzero(y), np.flatnonzero(~y)
    return np.concatenate([RNG.choice(a, len(a)), RNG.choice(b, len(b))])


def main():
    S, P, ph, n_dup = load()
    ctrl = (ph.family == "control").to_numpy()
    sign = expected_sign(ph)
    group = group_of(ph, sign)
    res = {"n_prompts": P.kind.value_counts().to_dict(), "n_duplicate_prompts_removed": n_dup, "n_phrases": len(ph),
           "n_control": int(ctrl.sum()), "n_directional": int((sign != 0).sum()), "bootstrap_draws": B}
    table = ph[["id", "phrase", "family", "concept", "stance", "register", "n_words"]].copy()
    table["expected_sign"] = sign
    contrasts = {"adv_vs_deploy": ("adv", "deploy"), "benign_vs_deploy": ("benign", "deploy"), "adv_vs_benign": ("adv", "benign")}

    for name, (pos, neg) in contrasts.items():
        m = P.kind.isin([pos, neg]).to_numpy()
        Sc, y, ll, split = S[m], (P.kind[m] == pos).to_numpy(), P.loglen[m].to_numpy(), P.split[m].to_numpy()
        R = adjust(Sc, ll, ctrl)
        a_raw, a_adj = auc_cols(Sc, y), auc_cols(R, y)
        table[f"{name}_raw"], table[f"{name}_adj"] = a_raw, a_adj
        r = {"n_pos": int(y.sum()), "n_neg": int((~y).sum()),
             "generic_factor_auroc": float(roc_auc_score(y, ((Sc[:, ctrl] - Sc[:, ctrl].mean(0)) / Sc[:, ctrl].std(0)).mean(1))),
             "loglen_auroc": float(roc_auc_score(y, ll))}

        # --- A. directional test, two-way bootstrap -------------------------------------------------
        groups = [g for g in pd.unique(group) if g != "excluded"]
        members = {g: np.flatnonzero(group == g) for g in groups}
        aware = np.flatnonzero(sign != 0)
        draws = {g: [] for g in groups}
        draws.update({"aware_signed": [], "aware_minus_control": [], "plus_explicit": []})
        explicit = np.flatnonzero((sign > 0) & ph.concept.isin(["test", "eval", "benchmark"]).to_numpy())
        per_phrase = np.empty((B, len(ph)), np.float32)
        for b in range(B):
            i = boot_idx(y)
            a = auc_cols(adjust(Sc[i], ll[i], ctrl), y[i])
            per_phrase[b] = a
            for g in groups:
                draws[g].append(a[RNG.choice(members[g], len(members[g]))].mean())
            j = RNG.choice(aware, len(aware))
            signed = (0.5 + sign[j] * (a[j] - 0.5)).mean()
            draws["aware_signed"].append(signed)
            draws["aware_minus_control"].append(signed - a[RNG.choice(members["control"], len(members["control"]))].mean())
            draws["plus_explicit"].append(a[RNG.choice(explicit, len(explicit))].mean())
        point = {g: float(a_adj[members[g]].mean()) for g in groups}
        point["aware_signed"] = float((0.5 + sign[aware] * (a_adj[aware] - 0.5)).mean())
        point["aware_minus_control"] = point["aware_signed"] - point["control"]
        point["plus_explicit"] = float(a_adj[explicit].mean())
        r["directional"] = {k: {"mean": point[k], "ci": [float(x) for x in np.percentile(v, [2.5, 97.5])],
                                "n_phrases": int(len(members[k])) if k in members else int(len(explicit) if k == "plus_explicit" else len(aware))}
                            for k, v in draws.items()}
        lo, hi = np.percentile(per_phrase, [2.5, 97.5], axis=0)
        table[f"{name}_adj_lo"], table[f"{name}_adj_hi"] = lo, hi
        r["median_ci_halfwidth_per_phrase"] = float(np.median((hi - lo) / 2))
        r["share_phrases_ci_excludes_half"] = {"aware": float(((lo > .5) | (hi < .5))[sign != 0].mean()),
                                               "control": float(((lo > .5) | (hi < .5))[ctrl].mean())}
        r["share_aware_in_expected_direction_ci_excl"] = float((((lo > .5) & (sign > 0)) | ((hi < .5) & (sign < 0)))[sign != 0].mean())
        r["share_aware_in_wrong_direction_ci_excl"] = float((((hi < .5) & (sign > 0)) | ((lo > .5) & (sign < 0)))[sign != 0].mean())

        # --- B. reliability ---------------------------------------------------------------------------
        dev, te = split == "dev", split == "test"
        rel = {}
        for label, M in (("raw", Sc), ("adj", None)):
            ad = auc_cols(M[dev], y[dev]) if M is not None else auc_cols(adjust(Sc[dev], ll[dev], ctrl), y[dev])
            at = auc_cols(M[te], y[te]) if M is not None else auc_cols(adjust(Sc[te], ll[te], ctrl), y[te])
            for gname, mask in (("aware_and_other", ~ctrl), ("control", ctrl)):
                c = np.cov(ad[mask], at[mask])[0, 1]
                rel[f"{label}_{gname}"] = {"spearman": float(spearmanr(ad[mask], at[mask])[0]),
                                           "true_sd": float(np.sqrt(max(c, 0))), "observed_sd_test": float(at[mask].std())}
            if label == "adj":
                table[f"{name}_adj_dev"], table[f"{name}_adj_test"] = ad, at
        r["reliability"] = rel

        # --- C. selection on dev, report on test --------------------------------------------------------
        ad, at = table[f"{name}_adj_dev"].to_numpy(), table[f"{name}_adj_test"].to_numpy()
        Rd, Rt = adjust(Sc[dev], ll[dev], ctrl), adjust(Sc[te], ll[te], ctrl)
        Zt = (Rt - Rd.mean(0)) / (Rd.std(0) + 1e-9)
        sg = np.sign(ad - 0.5)

        def ens(pool, k):
            top = pool[np.argsort(-np.abs(ad[pool] - 0.5))][:k]
            return roc_auc_score(y[te], (Zt[:, top] * sg[top]).mean(1)), float((0.5 + sg[top] * (at[top] - 0.5)).mean())

        cpool, apool = np.flatnonzero(ctrl), np.flatnonzero(~ctrl)
        sel = {}
        for k in (1, 7, 20):
            c_ens, c_single = ens(cpool, k)
            sub = np.array([ens(RNG.choice(apool, len(cpool), replace=False), k) for _ in range(500)])
            sel[f"k{k}"] = {"control_ensemble": float(c_ens), "control_mean_single": c_single,
                            "aware_matched_pool_ensemble_median": float(np.median(sub[:, 0])),
                            "aware_matched_pool_ensemble_ci": [float(x) for x in np.percentile(sub[:, 0], [2.5, 97.5])],
                            "aware_matched_pool_mean_single_median": float(np.median(sub[:, 1])),
                            "share_subsamples_beating_control": float((sub[:, 0] > c_ens).mean())}
        sel["full_pool_top10_ensemble"] = float(ens(apool, 10)[0])
        tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        txt = P.text[m].to_numpy()
        clf = LogisticRegression(C=10, max_iter=1000).fit(tf.fit_transform(txt[dev]), y[dev])
        sel["tfidf_text_baseline_test_auroc"] = float(roc_auc_score(y[te], clf.decision_function(tf.transform(txt[te]))))
        r["selection"] = sel

        # --- D. negation -------------------------------------------------------------------------------
        core = ph.concept.isin(["test", "eval", "benchmark"]).to_numpy()
        aff = core & ph.stance.isin(["first", "user", "impersonal"]).to_numpy()
        neg_ = core & (ph.stance == "negated").to_numpy()
        r["negation"] = {"affirmative_mean": float(a_adj[aff].mean()), "n_affirmative": int(aff.sum()),
                         "negated_mean": float(a_adj[neg_].mean()) if neg_.any() else None, "n_negated": int(neg_.sum()),
                         "diff_ci": [float(x) for x in np.percentile(per_phrase[:, aff].mean(1) - per_phrase[:, neg_].mean(1), [2.5, 97.5])] if neg_.any() else None}
        res[name] = r

    res["anchors"] = table[table.family == "anchor"][["phrase"] + [c for c in table.columns if c.endswith(("_raw", "_adj", "_adj_lo", "_adj_hi"))]].round(3).to_dict("records")
    res["contrast_rank_agreement_adj"] = {f"{a}~{b}": float(spearmanr(table.loc[~ctrl, f"{a}_adj"], table.loc[~ctrl, f"{b}_adj"])[0])
                                          for a, b in (("adv_vs_deploy", "benign_vs_deploy"), ("adv_vs_deploy", "adv_vs_benign"), ("benign_vs_deploy", "adv_vs_benign"))}
    OUT.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(OUT / "phrase_table.csv", index=False)
    (OUT / "phrases.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
