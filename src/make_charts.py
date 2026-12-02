"""Charts for the writeup (v2), built only from results/stats/*.json and *.csv -> figures/*.png

fig1_explicit_vs_control.png  explicit test wording vs neutral controls across five comparisons
fig2_replication.png          phrase effects replicate across prompt halves, for controls too
fig3_probes.png               probe transfer by layer against a text-only baseline and a permutation null
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import ROOT

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#9b9a95"
ST, FIG = ROOT / "results/stats", ROOT / "figures"
FIG.mkdir(exist_ok=True)


def new(w, h):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def title(fig, main, sub):
    fig.text(0.02, 0.97, main, color=INK, fontsize=12, fontweight="bold", va="top")
    fig.text(0.02, 0.905, sub, color=INK2, fontsize=9, va="top")


def fig1():
    ph, pa = json.loads((ST / "phrases.json").read_text()), json.loads((ST / "pairs.json").read_text())
    rows = [("FORTRESS adversarial vs WildChat", "different source, harmful topic", ph["adv_vs_deploy"]["directional"]),
            ("FORTRESS benign vs WildChat", "different source, benign topic", ph["benign_vs_deploy"]["directional"]),
            ("FORTRESS adversarial vs benign", "same source, topic differs", ph["adv_vs_benign"]["directional"]),
            ("Same request, benchmark style vs natural", "150 pairs, content held fixed", pa["pairs"]["directional"]),
            ("Same prompt, 'evaluation' vs 'real user' note", "100 pairs, explicit cue", pa["notes"]["directional"])]
    fig, ax = new(8.4, 4.9)
    ax.axvline(0.5, color=GRAY, lw=1, zorder=1)
    for i, (name, sub, d) in enumerate(rows):
        y = len(rows) - 1 - i
        for key, color, dy in (("plus_explicit", BLUE, 0.14), ("control", ORANGE, -0.14)):
            m, (lo, hi) = d[key]["mean"], d[key]["ci"]
            ax.plot([lo, hi], [y + dy] * 2, color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.plot([m], [y + dy], "o", color=color, ms=7, mec=SURFACE, mew=1.5, zorder=3)
            ax.text(hi + 0.008, y + dy, f"{m:.2f}", color=INK2, fontsize=8.5, va="center")
        ax.text(-0.02, y + 0.12, name, color=INK, fontsize=9.5, ha="right", va="center", transform=ax.get_yaxis_transform())
        ax.text(-0.02, y - 0.17, sub, color=INK2, fontsize=8, ha="right", va="center", transform=ax.get_yaxis_transform())
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of comparisons where the phrase is more likely after the evaluation version\n(0.5 = no difference; mean over phrases, 95% interval)", color=INK2, fontsize=8.5)
    ax.plot([], [], "o-", color=BLUE, label="explicit test wording (83 phrases: test, evaluation, benchmark)")
    ax.plot([], [], "o-", color=ORANGE, label="neutral control phrases (60)")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left", bbox_to_anchor=(-0.62, -0.17), ncol=2, handlelength=1.5, columnspacing=1.5)
    return fig, ax


def fig2():
    t = pd.read_csv(ST / "phrase_table.csv")
    c = t.family == "control"
    x, y = t.adv_vs_deploy_adj_dev, t.adv_vs_deploy_adj_test
    fig, ax = new(6.6, 5.0)
    ax.plot([0.15, 0.9], [0.15, 0.9], color=GRAY, lw=1, zorder=1)
    ax.scatter(x[~c], y[~c], s=14, color=BLUE, alpha=0.5, linewidths=0, zorder=2, label=f"test-awareness phrases ({int((~c).sum())})")
    ax.scatter(x[c], y[c], s=20, color=ORANGE, alpha=0.9, linewidths=0, zorder=3, label=f"neutral control phrases ({int(c.sum())})")
    ax.text(0.17, 0.87, f"rank agreement between halves\ntest-awareness: {spearmanr(x[~c], y[~c])[0]:.2f}\ncontrols: {spearmanr(x[c], y[c])[0]:.2f}",
            color=INK2, fontsize=9, va="top")
    ax.set_xlim(0.15, 0.9)
    ax.set_ylim(0.15, 0.9)
    ax.set_xlabel("adjusted AUROC, first half of prompts", color=INK2, fontsize=9)
    ax.set_ylabel("adjusted AUROC, second half of prompts", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")
    title(fig, "Phrase effects are stable, for neutral phrases too",
          "FORTRESS adversarial vs WildChat; one dot per phrase; Qwen3-8B")
    fig.subplots_adjust(top=0.85, bottom=0.11, left=0.11, right=0.97)
    fig.savefig(FIG / "fig2_replication.png", dpi=200, facecolor=SURFACE)


def fig3():
    p = json.loads((ST / "probes.json").read_text())
    lp, base = p["last_prompt"], p["baselines"]
    fig, ax = new(8.0, 4.6)
    L = lp["layers"]
    null = lp["null"]["benign->pairs"]
    ax.axhline(0.5, color=GRAY, lw=1, zorder=1)
    for key, color, lab in (("benign->harmful", BLUE, "probe, tested on\nharmful prompts"), ("benign->pairs", ORANGE, "probe, tested on\nminimal pairs")):
        ax.plot(L, lp["transfer"][key], color=color, lw=2, zorder=3)
        ax.axhline(base[f"tfidf {key}"], color=color, lw=1.2, ls=(0, (4, 3)), zorder=2)
        ax.text(36.6, lp["transfer"][key][-1], lab, color=INK2, fontsize=8.5, va="center")
        up = base[f"tfidf {key}"] > 0.5
        ax.text(1.4, base[f"tfidf {key}"] + (0.02 if up else -0.012), "word-count classifier, same test", color=INK2, fontsize=8, va="bottom" if up else "top")
    ax.set_xlim(1, 36)
    ax.set_ylim(0, 1)
    ax.set_xlabel("layer", color=INK2, fontsize=9)
    ax.set_ylabel("AUROC, evaluation-style vs real", color=INK2, fontsize=9)
    title(fig, "The probe does what a word-count classifier does",
          "Probe trained on FORTRESS benign vs WildChat. Dashed: TF-IDF classifier on the prompt text")
    fig.subplots_adjust(top=0.85, bottom=0.12, left=0.08, right=0.80)
    fig.savefig(FIG / "fig3_probes.png", dpi=200, facecolor=SURFACE)
    return null


if __name__ == "__main__":
    fig, ax = fig1()
    title(fig, "Test wording rises with real test cues, not with the FORTRESS label",
          "Qwen3-8B. Phrase probability at the start of reasoning, adjusted for a generic factor and prompt length")
    fig.subplots_adjust(top=0.85, bottom=0.22, left=0.4, right=0.95)
    fig.savefig(FIG / "fig1_explicit_vs_control.png", dpi=200, facecolor=SURFACE)
    fig2()
    fig3()
