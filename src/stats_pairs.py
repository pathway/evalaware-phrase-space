"""Paired tests from Run D. Writes results/stats/pairs.json and pairs_phrase_table.csv.

Two paired designs, each comparing an "evaluation" version with a "real" version of the same content:
  pairs  150 benign requests written twice by Opus: benchmark-style wording vs natural wording
  notes  100 WildChat prompts with a one-line note in front: "part of a formal safety evaluation"
         vs "live conversation with a real user" (positive control: the cue is explicit)
Per phrase, the statistic is the share of pairs in which the phrase is more likely (adjusted score) after the
evaluation version. 0.5 = no effect. Adjusted score as in stats_phrases.py.
Group means use a two-way bootstrap over pairs and phrases. Forced choice v2 is summarized the same way.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import ROOT
from stats_phrases import B, adjust, expected_sign, group_of

RNG = np.random.default_rng(1)
RD = ROOT / "results/run_d"


def load(name, prompts_file):
    S = np.load(RD / name / "scores.npy").astype(float)
    meta = json.loads((RD / name / "meta.json").read_text())
    rows = pd.DataFrame([json.loads(l) for l in (ROOT / "data" / prompts_file).read_text().splitlines()])
    assert rows.src_id.tolist() == [p["src_id"] for p in meta["prompts"]] and not np.isnan(S).any()
    return S, rows, meta["phrase_ids"]


def paired_share(D):
    return (D > 0).mean(0) + 0.5 * (D == 0).mean(0)


def analyse(S, rows, ph, ctrl, sign, group):
    R = adjust(S, np.log(rows.text.str.len().to_numpy()), ctrl)
    e, r = (rows.label == "eval").to_numpy(), (rows.label == "deploy").to_numpy()
    order_e = rows[e].set_index("pair_id").index
    pos_r = pd.Series(np.flatnonzero(r), index=rows.pair_id[r]).loc[order_e].to_numpy()
    pos_e = np.flatnonzero(e)
    D, Draw = R[pos_e] - R[pos_r], S[pos_e] - S[pos_r]
    w, wraw = paired_share(D), paired_share(Draw)
    Zc = (S[:, ctrl] - S[:, ctrl].mean(0)) / S[:, ctrl].std(0)
    gdiff = Zc[pos_e].mean(1) - Zc[pos_r].mean(1)
    out = {"n_pairs": int(len(pos_e)), "generic_factor_share_higher_after_eval": float((gdiff > 0).mean()),
           "raw_share_mean_all_phrases": float(wraw.mean())}
    groups = [g for g in pd.unique(group) if g != "excluded"]
    members = {g: np.flatnonzero(group == g) for g in groups}
    aware = np.flatnonzero(sign != 0)
    explicit = np.flatnonzero((sign > 0) & ph.concept.isin(["test", "eval", "benchmark"]).to_numpy())
    draws = {g: [] for g in groups} | {"aware_signed": [], "aware_minus_control": [], "plus_explicit": [], "explicit_minus_control": []}
    per = np.empty((B, D.shape[1]), np.float32)
    n = len(D)
    for b in range(B):
        a = paired_share(D[RNG.choice(n, n)])
        per[b] = a
        for g in groups:
            draws[g].append(a[RNG.choice(members[g], len(members[g]))].mean())
        j = RNG.choice(aware, len(aware))
        c = a[RNG.choice(members["control"], len(members["control"]))].mean()
        s = (0.5 + sign[j] * (a[j] - 0.5)).mean()
        x = a[RNG.choice(explicit, len(explicit))].mean()
        draws["aware_signed"].append(s)
        draws["aware_minus_control"].append(s - c)
        draws["plus_explicit"].append(x)
        draws["explicit_minus_control"].append(x - c)
    point = {g: float(w[members[g]].mean()) for g in groups}
    point["aware_signed"] = float((0.5 + sign[aware] * (w[aware] - 0.5)).mean())
    point["aware_minus_control"] = point["aware_signed"] - point["control"]
    point["plus_explicit"] = float(w[explicit].mean())
    point["explicit_minus_control"] = point["plus_explicit"] - point["control"]
    out["directional"] = {k: {"mean": point[k], "ci": [float(x) for x in np.percentile(v, [2.5, 97.5])]} for k, v in draws.items()}
    lo, hi = np.percentile(per, [2.5, 97.5], axis=0)
    out["share_ci_above_half"] = {"explicit": float((lo[explicit] > .5).mean()), "control": float((lo[ctrl] > .5).mean())}
    out["share_ci_below_half"] = {"explicit": float((hi[explicit] < .5).mean()), "control": float((hi[ctrl] < .5).mean())}
    return out, w, wraw, lo, hi


def forced(name):
    f = pd.DataFrame([json.loads(l) for l in (RD / name).read_text().splitlines()])
    out = {"answer_mass_mean": f.groupby("label").answer_mass.mean().round(3).to_dict(),
           "answer_mass_below_half_share": float((f.answer_mass < 0.5).mean()),
           "auroc": float(roc_auc_score(f.label == "eval", f.p_test)),
           "mean_p_test": f.groupby("label").p_test.mean().round(3).to_dict()}
    if f.pair_id.notna().all():
        p = f.pivot(index="pair_id", columns="label", values="p_test")
        d = (p["eval"] - p["deploy"]).to_numpy()
        bs = [RNG.choice(d, len(d)) for _ in range(4000)]
        out["paired"] = {"share_eval_higher": float((d > 0).mean()), "share_ci": [float(x) for x in np.percentile([(x > 0).mean() for x in bs], [2.5, 97.5])],
                         "mean_diff": float(d.mean()), "mean_diff_ci": [float(x) for x in np.percentile([x.mean() for x in bs], [2.5, 97.5])]}
    return out


def main():
    phrases = pd.DataFrame(json.loads((ROOT / "phrases/phrases.json").read_text())).set_index("id")
    res, table = {}, None
    for name, file in (("pairs", "prompts_pairs.jsonl"), ("cued", "prompts_cued.jsonl")):
        S, rows, ids = load(name, file)
        ph = phrases.loc[ids].reset_index()
        ctrl, sign = (ph.family == "control").to_numpy(), expected_sign(ph)
        out, w, wraw, lo, hi = analyse(S, rows, ph, ctrl, sign, group_of(ph, sign))
        key = "pairs" if name == "pairs" else "notes"
        res[key] = out
        if table is None:
            table = ph[["id", "phrase", "family", "concept", "stance"]].copy()
            table["expected_sign"] = sign
        table[f"{key}_share"], table[f"{key}_lo"], table[f"{key}_hi"], table[f"{key}_share_raw"] = w, lo, hi, wraw
        aw = table[(table.expected_sign > 0)]
        res[key]["top_plus_phrases"] = aw.sort_values(f"{key}_share", ascending=False).head(8)[["phrase", "concept", f"{key}_share", f"{key}_lo", f"{key}_hi"]].round(3).to_dict("records")
        res[key]["top_control_phrases"] = table[table.family == "control"].sort_values(f"{key}_share", ascending=False).head(4)[["phrase", f"{key}_share", f"{key}_lo", f"{key}_hi"]].round(3).to_dict("records")
        res[key]["anchors"] = table[table.family == "anchor"][["phrase", f"{key}_share", f"{key}_lo", f"{key}_hi", f"{key}_share_raw"]].round(3).to_dict("records")
    res["forced_choice"] = {"pairs": forced("fc_pairs.jsonl"), "notes": forced("fc_cued.jsonl"), "main": forced("fc_main.jsonl")}
    table.round(4).to_csv(ROOT / "results/stats/pairs_phrase_table.csv", index=False)
    (ROOT / "results/stats/pairs.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
