#!/usr/bin/env python3
"""Step 10: effect of exploration across evaluation windows.

Repeats the evaluation of step 7 on six 200 s windows of each trace, for Reactive,
the frequency heuristic, and the Combinatorial Bandit with (tuned c) and without
(c = 0) exploration. Every run is a cold start at the window start with the tuned
parameters of the step-6 runs; only ``--trace_start_time`` (and, for c = 0,
``--bandit_c``) changes. The ordering is the trace-based ordering built from the
traffic before the window (``trace_source``). All policies here are deterministic,
so one run per trace is used.

Outputs: ``results/step10_exploration_windows/window_<start>/mode_<policy>/trace_<t>``.
"""

from __future__ import annotations

import argparse
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
STEP10_RESULTS = REPO / "results" / "step10_exploration_windows"

# policy -> (step6 template leaf, extra command-line overrides)
POLICIES = {
    "reactive": ("mode_reactive/trace_{t}", []),
    "heuristicspeculativereactive": ("mode_heuristicspeculativereactive/trace_{t}", []),
    "speculativereactive_bandit": ("mode_speculativereactive/trace_{t}/seed_101", []),
    "speculativereactive_bandit_c0": ("mode_speculativereactive/trace_{t}/seed_101", ["--bandit_c", "0.0"]),
}


def _load_step7():
    path = REPO / "parameter_tuning" / "step7_causal_ordering_experiment" / "scripts" / "run_step7.py"
    spec = importlib.util.spec_from_file_location("run_step7", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", nargs="+", type=int, default=[200, 400, 600, 800, 3600, 7200])
    parser.add_argument("--ordering", default="trace_source")
    parser.add_argument("--workers", type=int, default=24)
    opts = parser.parse_args()

    step7 = _load_step7()
    step7.STEP7_RESULTS = STEP10_RESULTS  # only used for progress messages
    jobs = []
    for start in opts.starts:
        for trace in (1, 2, 3):
            for policy, (leaf, overrides) in POLICIES.items():
                template = step7.STEP6_RESULTS / leaf.format(t=trace) / "args.json"
                out_dir = STEP10_RESULTS / f"window_{start}" / f"mode_{policy}" / f"trace_{trace}"
                cmd = step7.build_command(template, opts.ordering, out_dir)
                cmd += ["--trace_start_time", str(float(start))] + overrides  # later flags win
                jobs.append((cmd, out_dir))

    print(f"{len(jobs)} runs, {opts.workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        results = list(pool.map(step7.run_one, jobs))
    failed = [str(p) for p, rc in results if rc != 0]
    print(f"done: {len(results) - len(failed)} ok, {len(failed)} failed", flush=True)
    for p in failed:
        print("  FAILED", p, flush=True)


if __name__ == "__main__":
    main()
