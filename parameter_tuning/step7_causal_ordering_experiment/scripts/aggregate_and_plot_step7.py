#!/usr/bin/env python3
"""Aggregate and plot the step7 causal-ordering held-out runs.

Reuses the step6 aggregation (1-second buckets) and the step6 plotting code
unchanged, so figures have exactly the same formatting as
``step6_held_out_experiment/plots/final_hitrate_held_out.pdf``.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

STEP7_DIR = Path(__file__).resolve().parents[1]
REPO = STEP7_DIR.parents[1]
STEP6_DIR = STEP7_DIR.parent / "step6_held_out_experiment"
RESULTS_ROOT = REPO / "results" / "step7_causal_ordering_experiment"
PLOTS_DIR = STEP7_DIR / "plots"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    plot = _load(STEP6_DIR / "scripts" / "plot_final_hitrate.py", "plot_final_hitrate")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for ordering_dir in sorted(p for p in RESULTS_ROOT.glob("ordering_*") if p.is_dir()):
        subprocess.check_call(
            [sys.executable, str(STEP6_DIR / "aggregate_step6_held_out.py"),
             "--root", str(ordering_dir), "--force"]
        )
        plot.PLOTS_DIR = PLOTS_DIR / ordering_dir.name
        out_base = plot.plot_hitrate_vs_time(ordering_dir)
        for suffix in (".png", ".pdf"):
            target = PLOTS_DIR / f"final_hitrate_held_out_{ordering_dir.name}{suffix}"
            shutil.move(str(out_base.with_suffix(suffix)), target)
            print(f"Wrote {target}")
        plot.PLOTS_DIR.rmdir()


if __name__ == "__main__":
    main()
