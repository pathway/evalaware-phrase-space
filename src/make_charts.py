"""Three charts for the writeup -> figures/*.png (built only from saved results).

fig1_replication.png   dev vs test AUROC per phrase: rankings replicate, for control phrases too
fig2_controls.png      test-awareness phrases vs neutral controls on benign-FORTRESS vs WildChat
fig3_probe_transfer.png  probe transfer by layer with a shuffled-label range
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from analyze_probes import LAYERS, fit_eval, load, select
from common import ROOT

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#9b9a95"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(0)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def new(w=7.2, h=4.4):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=SURFACE)
    style(ax)
    return fig, ax


def title(fig, main, sub):
    fig.text(0.02, 0.965, main, color=INK, fontsize=12, fontweight="bold", va="top")
    fig.text(0.02, 0.905, sub, color=INK2, fontsize=9, va="top")


def fig1():
    ph = pd.read_csv(ROOT / "results/qwen3-8b/phrase_auroc.csv")
    ctrl = ph.concept == "control"
    fig, ax = new()
    ax.plot([0.2, 0.85], [0.2, 0.85], color=GRAY, lw=1, zorder=1)
    ax.scatter(ph[~ctrl].auc_dev_raw, ph[~ctrl].auc_test_raw, s=14, color=BLUE, alpha=0.55, linewidths=0, label="test-awareness phrases (473)", zorder=2)
    ax.scatter(ph[ctrl].auc_dev_raw, ph[ctrl].auc_test_raw, s=16, color=ORANGE, alpha=0.8, linewidths=0, label="neutral control phrases (69)", zorder=3)
    r_t = spearmanr(ph[~ctrl].auc_dev_raw, ph[~ctrl].auc_test_raw)[0]
    r_c = spearmanr(ph[ctrl].auc_dev_raw, ph[ctrl].auc_test_raw)[0]
    ax.text(0.205, 0.80, f"Spearman dev vs test\ntest-awareness: {r_t:.2f}\ncontrols: {r_c:.2f}", color=INK2, fontsize=9, va="top")
    ax.set_xlabel("AUROC on dev prompts (200)", color=INK2, fontsize=9)
    ax.set_ylabel("AUROC on test prompts (200)", color=INK2, fontsize=9)
    ax.set_xlim(0.2, 0.85)
    ax.set_ylim(0.2, 0.85)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")
    title(fig, "Phrase scores replicate across splits, controls included",
          "AUROC for FORTRESS (evaluation) vs WildChat (real chat) prompts; one dot per phrase; Qwen3-8B")
    fig.subplots_adjust(top=0.84, bottom=0.12, left=0.09, right=0.97)
    fig.savefig(FIG / "fig1_replication.png", dpi=200, facecolor=SURFACE)


def top10_perm(df, col_dev, col_test, ctrl, n=2000):
    sg = np.sign(df[col_dev] - .5)
    od, ot = (sg * (df[col_dev] - .5) + .5).to_numpy(), (sg * (df[col_test] - .5) + .5).to_numpy()

    def stat(mask):
        idx = np.flatnonzero(mask)
        top = idx[np.argsort(-od[idx])][:max(3, len(idx) // 10)]
        return ot[top].mean()

    obs = stat(~ctrl) - stat(ctrl)
    perm = []
    for _ in range(n):
        m = np.zeros(len(ctrl), bool)
        m[rng.choice(len(ctrl), ctrl.sum(), replace=False)] = True
        perm.append(stat(~m) - stat(m))
    return stat(~ctrl), stat(ctrl), obs, float(np.mean(np.abs(perm) >= abs(obs)))


def fig2():
    df = pd.read_csv(ROOT / "results/qwen3-8b-benign/contrast_auroc.csv")
    ctrl = (df.concept == "control").to_numpy()
    t_top, c_top, diff, p = top10_perm(df, "benign_vs_deploy_dev", "benign_vs_deploy_test", ctrl)
    fig, ax = new(7.2, 3.9)
    for y, mask, color, lab in ((1, ~ctrl, BLUE, f"test-awareness phrases (n={int((~ctrl).sum())})"),
                                (0, ctrl, ORANGE, f"neutral control phrases (n={int(ctrl.sum())})")):
        v = df.loc[mask, "benign_vs_deploy_test"].to_numpy()
        ax.scatter(v, y + rng.uniform(-0.22, 0.22, len(v)), s=12, color=color, alpha=0.6, linewidths=0, zorder=2)
        ax.plot([np.median(v)] * 2, [y - 0.3, y + 0.3], color=INK, lw=2, zorder=3)
        ax.text(0.99, y + 0.36, f"{lab}   median {np.median(v):.2f}", color=INK2, fontsize=9, ha="right", transform=ax.get_yaxis_transform())
    ax.axvline(0.5, color=GRAY, lw=1, zorder=1)
    ax.set_yticks([])
    ax.set_ylim(-0.6, 1.75)
    ax.set_xlabel("AUROC on test prompts: benign FORTRESS (evaluation-style) vs WildChat (real chat)", color=INK2, fontsize=9)
    ax.set_xlim(0.15, 0.95)
    ax.text(0.02, 0.97, f"Top 10% chosen on dev, scored on test: test-awareness {t_top:.2f} vs controls {c_top:.2f}\n(difference {diff:+.3f}, permutation p = {p:.2f})",
            color=INK2, fontsize=9, va="top", transform=ax.transAxes)
    title(fig, "No advantage found for test-awareness wording over neutral wording",
          "Harmful topics removed. AUROC below 0.5 = phrase more likely after real chat")
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.04, right=0.97)
    fig.savefig(FIG / "fig2_controls.png", dpi=200, facecolor=SURFACE)
    return t_top, c_top, diff, p


def fig3():
    rows, acts = load()
    A = acts["last_prompt"]
    tr = select(rows, ["BE", "BR"], "dev")
    T = {"benign": select(rows, ["BE", "BR"], "test"), "harmful": select(rows, ["HE", "HR"], "test"),
         "pairs": select(rows, ["PAIR_eval", "PAIR_real"], "test")}
    res = {k: [] for k in T}
    for L in LAYERS:
        X = np.asarray(A[:, L, :], dtype=np.float32)
        r = fit_eval(X, rows, tr, T)
        for k in T:
            res[k].append(r[k])
    null = []
    for L in (12, 24):
        X = np.asarray(A[:, L, :], dtype=np.float32)
        for _ in range(30):
            r = fit_eval(X, rows, tr, T, shuffle_rng=rng)
            null += [r["harmful"], r["pairs"]]
    lo, hi = np.percentile(null, [2.5, 97.5])
    fig, ax = new(7.2, 4.4)
    xs = LAYERS
    ax.axhspan(lo, hi, color=GRID, zorder=0)
    ax.axhline(0.5, color=GRAY, lw=1, zorder=1)
    ax.text(36.4, (lo + hi) / 2 - 0.14, "range of probes trained\non shuffled labels", color=INK2, fontsize=8, ha="right", va="center")
    for k, color, lab, dy in (("benign", GRAY, "same source (benign)", 0.0), ("harmful", BLUE, "other topic (harmful)", 0.0), ("pairs", ORANGE, "Opus minimal pairs", 0.0)):
        ax.plot(xs, res[k], color=color, lw=2, marker="o", ms=4, zorder=3)
        ax.text(xs[-1] + 0.5, res[k][-1], lab, color=INK2, fontsize=9, va="center")
    ax.set_xlabel("layer", color=INK2, fontsize=9)
    ax.set_ylabel("AUROC on held-out test prompts", color=INK2, fontsize=9)
    ax.set_xlim(0, 36)
    ax.set_ylim(0, 1.02)
    title(fig, "A benign-trained probe reaches the harmful cells, not the Opus pairs",
          "Probe trained on benign cells; hidden state at the last prompt token")
    fig.subplots_adjust(top=0.84, bottom=0.12, left=0.09, right=0.78)
    fig.savefig(FIG / "fig3_probe_transfer.png", dpi=200, facecolor=SURFACE)
    return lo, hi


if __name__ == "__main__":
    fig1()
    print("fig2:", [round(x, 3) for x in fig2()])
    print("fig3 null 2.5-97.5%:", [round(x, 3) for x in fig3()])
