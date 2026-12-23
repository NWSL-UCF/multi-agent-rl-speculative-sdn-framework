#!/usr/bin/env python3
"""Aggregate the step-10 runs and summarise all windows.

Per window and policy: time-averaged hit rate (the step-6 one-second-bucket
aggregation over the three traces), packet-weighted hit rate, and per-trace hit
rates. Reads the raw runs in ``results/step10_exploration_windows`` when they are
present (and re-aggregates them), otherwise the tracked copies in ``../results``.
Writes a CSV/Markdown table and a grouped bar chart.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEP_DIR = Path(__file__).resolve().parents[1]
REPO = STEP_DIR.parents[1]
STEP6_DIR = STEP_DIR.parent / "step6_held_out_experiment"
RAW = REPO / "results" / "step10_exploration_windows"
TRACKED = STEP_DIR / "results"

# label, mode folder, colour
POLICIES = [
    ("Reactive", "mode_reactive", "#FF5500"),
    ("Heuristic", "mode_heuristicspeculativereactive", "#CC00FF"),
    ("Bandit (c=0.5)", "mode_speculativereactive_bandit", "#0055FF"),
    ("Bandit (c=0)", "mode_speculativereactive_bandit_c0", "#FFAA00"),
]

plt.rcParams.update({
    "font.size": 18, "axes.labelsize": 18, "xtick.labelsize": 16, "ytick.labelsize": 16,
    "legend.fontsize": 14, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "black", "grid.color": "#dddddd", "pdf.fonttype": 42, "ps.fonttype": 42,
})


def summarise(mode_dir: Path) -> dict:
    agg = json.loads((mode_dir / "summary.json").read_text())
    per_trace = {t: json.loads((mode_dir / f"trace_{t}" / "summary.json").read_text()) for t in (1, 2, 3)}
    packets = sum(s["total_packets"] for s in per_trace.values())
    hits = sum(s["total_hits"] for s in per_trace.values())
    return {
        "packets": packets,
        "time_avg_hit_rate": round(agg["average_hitrate_per_lti"], 2),
        "packet_weighted_hit_rate": round(100.0 * hits / packets, 2),
        **{f"trace_{t}_hit_rate": round(s["overall_hit_rate"], 2) for t, s in per_trace.items()},
    }


def main() -> None:
    root = RAW if RAW.exists() else TRACKED
    windows = sorted(int(p.name.split("_")[1]) for p in root.glob("window_*"))
    if root == RAW:
        for start in windows:
            subprocess.check_call(
                [sys.executable, str(STEP6_DIR / "aggregate_step6_held_out.py"),
                 "--root", str(RAW / f"window_{start}"), "--force"],
                stdout=subprocess.DEVNULL,
            )

    rows = []
    for start in windows:
        for label, folder, _ in POLICIES:
            rows.append({"window": f"{start}-{start + 200}", "policy": label,
                         **summarise(root / f"window_{start}" / folder)})

    fields = list(rows[0].keys())
    with open(STEP_DIR / "exploration_windows_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with open(STEP_DIR / "exploration_windows_results.md", "w") as f:
        f.write("| " + " | ".join(fields) + " |\n|" + "---|" * len(fields) + "\n")
        for row in rows:
            f.write("| " + " | ".join(str(row[k]) for k in fields) + " |\n")

    labels = [f"{s}-{s + 200}" for s in windows]
    fig, ax = plt.subplots(figsize=(12.0, 5.5))
    width = 0.8 / len(POLICIES)
    for i, (label, _, colour) in enumerate(POLICIES):
        values = [r["time_avg_hit_rate"] for r in rows if r["policy"] == label]
        xs = [x - 0.4 + width * (i + 0.5) for x in range(len(labels))]
        ax.bar(xs, values, width=width, color=colour, label=label, zorder=3)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Evaluation window (s)")
    ax.set_ylabel("Time-averaged Hit Rate (%)")
    ax.set_ylim(40, 100)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.6, linestyle="-", linewidth=0.6)
    ax.legend(loc="upper center", ncol=4, frameon=True, framealpha=0.95, edgecolor="#cccccc")
    plots = STEP_DIR / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(plots / f"exploration_windows_hitrate{suffix}", dpi=180, bbox_inches="tight", pad_inches=0.06)
    print(f"read {root.relative_to(REPO)}; wrote the results table and {plots.relative_to(REPO)}")


if __name__ == "__main__":
    main()
