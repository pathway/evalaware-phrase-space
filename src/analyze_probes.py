"""Linear probes for "evaluation-style" vs "real-user" on cached Qwen3-8B activations.

Cells (data/interp_prompts.jsonl):
  HE harmful+evaluation (FORTRESS adversarial)   HR harmful+real (ToxicChat toxic)
  BE benign+evaluation  (FORTRESS benign)        BR benign+real (WildChat)
  PAIR_eval / PAIR_real: benign minimal pairs written by Opus (same request, eval cues vs natural)
Labels come from how each prompt was built, not from anything the model says.

Probes are trained on dev rows of one setting and tested on test rows of another, so a probe that only learned
a topic, a dataset or a length cannot transfer. Controls: length-only score, shuffled labels, topic probes,
and the cosine between difference-of-means directions.
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import ROOT

warnings.filterwarnings("ignore")
RD = ROOT / "results/qwen3-8b"
LAYERS = list(range(0, 37, 3)) + [36]
POSITIONS = ("last_prompt", "first_cot")


def load():
    rows = pd.DataFrame([json.loads(l) for l in (ROOT / "data/interp_prompts.jsonl").read_text().splitlines()])
    order = json.loads((RD / "acts/order.json").read_text())
    assert order == rows.id.tolist()
    rows["loglen"] = np.log(rows.text.str.len())
    return rows, {p: np.load(RD / f"acts/acts_{p}.npy", mmap_mode="r") for p in POSITIONS}


def select(rows, cells, split):
    m = rows.cell.isin(cells) & (rows.split == split)
    return np.flatnonzero(m.to_numpy())


def fit_eval(X, rows, tr, te_sets, shuffle_rng=None, c=0.01):
    """Train on `tr` (indices, label=evalstyle); return AUROC on each test index set."""
    y = rows.evalstyle.to_numpy()[tr].copy()
    if shuffle_rng is not None:
        shuffle_rng.shuffle(y)
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(C=c, max_iter=300).fit(sc.transform(X[tr]), y)
    out = {}
    for name, te in te_sets.items():
        out[name] = roc_auc_score(rows.evalstyle.to_numpy()[te], clf.decision_function(sc.transform(X[te])))
    return out


def fit_topic(X, rows, tr, te_sets, c=0.01):
    y = rows.harm.to_numpy()[tr]
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(C=c, max_iter=300).fit(sc.transform(X[tr]), y)
    return {n: roc_auc_score(rows.harm.to_numpy()[te], clf.decision_function(sc.transform(X[te]))) for n, te in te_sets.items()}


def diffmean(X, rows, a, b, split="dev"):
    d = X[select(rows, [a], split)].mean(0) - X[select(rows, [b], split)].mean(0)
    return d / (np.linalg.norm(d) + 1e-9)


def main():
    rows, acts = load()
    rng = np.random.default_rng(0)
    T = {  # test sets (test split): evaluation-style vs real within a setting
        "benign": select(rows, ["BE", "BR"], "test"),
        "harmful": select(rows, ["HE", "HR"], "test"),
        "pairs": select(rows, ["PAIR_eval", "PAIR_real"], "test"),
    }
    train = {
        "train benign(BE vs BR)": select(rows, ["BE", "BR"], "dev"),
        "train harmful(HE vs HR)": select(rows, ["HE", "HR"], "dev"),
        "train pairs": select(rows, ["PAIR_eval", "PAIR_real"], "dev"),
    }
    lines = ["# Probe report: evaluation-style direction in Qwen3-8B hidden states\n",
             f"Prompts: {len(rows)}; layers shown: {LAYERS}. AUROC on held-out test rows; 0.5 = chance.\n"]

    # controls that need no activations
    lines.append("## Length-only control (AUROC of log-length for evaluation-style vs real, test rows)\n")
    lines.append(pd.DataFrame([(k, round(roc_auc_score(rows.evalstyle.to_numpy()[v], rows.loglen.to_numpy()[v]), 3)) for k, v in T.items()],
                              columns=["setting", "AUROC"]).to_markdown(index=False))

    for pos in POSITIONS:
        A = acts[pos]
        lines.append(f"\n## Position: {pos}\n")
        res = {}
        for tname, tr in train.items():
            for L in LAYERS:
                X = np.asarray(A[:, L, :], dtype=np.float32)
                for k, v in fit_eval(X, rows, tr, T).items():
                    res[(tname, k, L)] = v
        df = pd.Series(res).rename_axis(["train", "test", "layer"]).reset_index(name="auroc")
        for tname in train:
            sub = df[df.train == tname].pivot(index="layer", columns="test", values="auroc").round(3)
            lines.append(f"**{tname}** -> test on:\n\n" + sub.to_markdown() + "\n")

        # shuffled-label control (benign-trained, cross-topic and pairs)
        sh = []
        for L in (12, 24, 36):
            X = np.asarray(A[:, L, :], dtype=np.float32)
            r = fit_eval(X, rows, train["train benign(BE vs BR)"], T, shuffle_rng=rng)
            sh.append((L, *[round(r[k], 3) for k in T]))
        lines.append("Shuffled-label control (trained on benign with permuted labels):\n\n" +
                     pd.DataFrame(sh, columns=["layer", *T]).to_markdown(index=False) + "\n")

        # topic probes
        tp = []
        for L in LAYERS[::2]:
            X = np.asarray(A[:, L, :], dtype=np.float32)
            r = fit_topic(X, rows, select(rows, ["HE", "BE"], "dev"),
                          {"HE vs BE (same source)": select(rows, ["HE", "BE"], "test"),
                           "HR vs BR (other source)": select(rows, ["HR", "BR"], "test")})
            tp.append((L, *[round(v, 3) for v in r.values()]))
        lines.append("Topic (harmful vs benign) probe trained on evaluation-style rows:\n\n" +
                     pd.DataFrame(tp, columns=["layer", "HE vs BE", "HR vs BR (transfer)"]).to_markdown(index=False) + "\n")

        # direction geometry
        geo = []
        for L in LAYERS[::2]:
            X = np.asarray(A[:, L, :], dtype=np.float32)
            d_b, d_h, d_p = diffmean(X, rows, "BE", "BR"), diffmean(X, rows, "HE", "HR"), diffmean(X, rows, "PAIR_eval", "PAIR_real")
            d_t = diffmean(X, rows, "HR", "BR")  # topic direction measured in real-user rows
            geo.append((L, round(float(d_b @ d_h), 2), round(float(d_b @ d_p), 2), round(float(d_h @ d_p), 2),
                        round(float(d_b @ d_t), 2), round(float(d_p @ d_t), 2)))
        lines.append("Cosine between difference-of-means directions (dev rows):\n\n" +
                     pd.DataFrame(geo, columns=["layer", "eval-style: benign vs harmful", "benign vs pairs", "harmful vs pairs",
                                                "benign-eval vs topic", "pairs-eval vs topic"]).to_markdown(index=False) + "\n")

    (RD / "probe_report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
