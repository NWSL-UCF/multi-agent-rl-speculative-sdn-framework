#!/usr/bin/env python3
"""Three-panel overhead figure: RSS and peak RSS (original step-5 runs) and
the learner's per-LTI time (timed runs in this folder).

Usage: plot_resource_overhead.py [output pdf]
"""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

STEP = Path(__file__).resolve().parents[1]
HERE = STEP / "results"
BASE = STEP.parent / "step5_overhead_analysis" / "memory_and_cpu"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else STEP / "plots" / "resource_overhead.pdf"
SERIES = [
    {"subdir": "reactive", "label": "Reactive", "color": "#FF5500", "hatch": "//", "timing": None},
    {"subdir": "speculativereactive_bandit", "label": "Bandit", "color": "#0055FF", "hatch": "\\\\", "timing": "bandit"},
    {"subdir": "speculativereactive_ppo", "label": "PPO", "color": "#9467BD", "hatch": "xx", "timing": "ppo"},
    {"subdir": "speculativereactive_dqn", "label": "DQN", "color": "#2CA02C", "hatch": "..", "timing": "dqn"},
]
LTI_MS = 100.0
plt.rcParams.update({"font.size": 21, "axes.labelsize": 21, "xtick.labelsize": 17, "ytick.labelsize": 18,
                     "axes.titlesize": 20, "figure.facecolor": "white", "axes.facecolor": "white",
                     "axes.edgecolor": "black", "grid.color": "#dddddd", "pdf.fonttype": 42, "ps.fonttype": 42})


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.6, linestyle="-", linewidth=0.6)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)


def short(label):
    return "Reac." if label == "Reactive" else label


rss, peak, cpu = [], [], []
for s in SERIES:
    df = pd.read_csv(BASE / s["subdir"] / "lti_resource_metrics.csv").sort_values("lti_number")
    rss.append(df["avg_rss_mb"].astype(float).values)
    peak.append(float(df["peak_rss_mb"].max()))
    cpu.append(float(df["cpu_time_s_delta"].astype(float).sum()))
    print(f"{s['label']}: cpu={cpu[-1]:.1f} s, peak_rss={peak[-1]:.0f} MB")

fig, (ax_rss, ax_peak, ax_lti) = plt.subplots(1, 3, figsize=(12.6, 4.3), gridspec_kw={"width_ratios": [1, 1, 1.5]})
pos = [i * 0.5 for i in range(len(SERIES))]
colors = [s["color"] for s in SERIES]

bp = ax_rss.boxplot(rss, positions=pos, patch_artist=True, widths=0.3, showfliers=False,
                    medianprops={"color": "black", "linewidth": 1.6}, whiskerprops={"color": "black", "linewidth": 1.0},
                    capprops={"color": "black", "linewidth": 1.0}, boxprops={"linewidth": 1.0, "edgecolor": "black"})
for patch, c in zip(bp["boxes"], colors):
    patch.set_facecolor(c)
    patch.set_alpha(0.75)
ax_rss.set_ylabel("RSS (MB)")
ax_rss.set_title("(a) RSS")
ax_rss.set_ylim(500, 880)


def bars(ax, values, ylabel, title, fmt, ylim=None):
    bs = ax.bar(pos, values, color=colors, width=0.3, edgecolor="black", linewidth=0.8, alpha=0.9)
    for b, s in zip(bs, SERIES):
        b.set_hatch(s["hatch"])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(*(ylim or (0, max(values) * 1.18)))
    for b, v in zip(bs, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center", va="bottom", fontsize=16)


bars(ax_peak, peak, "Peak RSS (MB)", "(b) Peak RSS", "{:.0f}", ylim=(500, 880))
for ax in (ax_rss, ax_peak):
    ax.set_xticks(pos)
    ax.set_xticklabels([short(s["label"]) for s in SERIES], rotation=90)
    ax.set_xlim(-0.4, pos[-1] + 0.4)
    style(ax)

timed = [s for s in SERIES if s["timing"]]
tpos = [i * 0.5 for i in range(len(timed))]
tick_labels = []
for x, s in zip(tpos, timed):
    ms = pd.read_csv(HERE / f"lti_timing_{s['timing']}.csv").iloc[1:]["learner_s"] * 1000.0
    med, mx = ms.median(), ms.max()
    ax_lti.bar(x, med, width=0.3, color=s["color"], edgecolor="black", linewidth=0.8, alpha=0.9, hatch=s["hatch"])
    ax_lti.errorbar(x, med, yerr=[[0], [mx - med]], color="black", capsize=5, linewidth=1.2)
    tick_labels.append(f"{s['label']}\n{med:.1f} ms")
    print(f"{s['label']}: learner median {med:.1f} ms, max {mx:.1f} ms")
ax_lti.axhline(LTI_MS, color="red", linestyle="--", linewidth=1.5)
ax_lti.text(-0.33, LTI_MS * 1.25, "LTI = 100 ms", color="red", fontsize=16, ha="left", va="bottom")
ax_lti.set_yscale("log")
ax_lti.set_ylim(0.1, 1000)
ax_lti.set_xticks(tpos)
ax_lti.set_xticklabels(tick_labels, fontsize=15)
ax_lti.set_xlim(-0.4, tpos[-1] + 0.4)
ax_lti.set_ylabel("Time per LTI (ms)", fontsize=21)
ax_lti.set_title("(c) Learner Time")
style(ax_lti)

fig.tight_layout(w_pad=1.4)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.06)
fig.savefig(OUT.with_suffix(".png"), dpi=110, bbox_inches="tight", pad_inches=0.06)
