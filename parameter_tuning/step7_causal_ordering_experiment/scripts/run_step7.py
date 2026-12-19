#!/usr/bin/env python3
"""Re-run the step6 held-out experiment (200-400 s) under causal flow orderings.

Every leaf run of ``results/step6_held_out_experiment`` is repeated with the same
arguments, changing only ``--ordering``:

  - ``trace_source``:      flows seen before the window in trace order, unseen flows by source
  - ``trace_destination``: flows seen before the window in trace order, unseen flows by destination

Outputs go to ``results/step7_causal_ordering_experiment/ordering_<name>/mode_*/...``
with the same layout as step6.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
STEP6_RESULTS = REPO / "results" / "step6_held_out_experiment"
STEP7_RESULTS = REPO / "results" / "step7_causal_ordering_experiment"
CODE_DIR = REPO / "code"

import re

# Only keys that are real main.py command-line options are replayed.
VALID_KEYS = set(re.findall(r"add_argument\('--(\w+)'", (CODE_DIR / "main.py").read_text()))
SKIP_KEYS = {"base_path", "pcap_base_path", "ordering", "objective"}
FLAG_KEYS = {"enable_per_packet_logging", "enable_resource_logging"}


def build_command(args_json: Path, ordering: str, out_dir: Path) -> list[str]:
    stored = json.loads(args_json.read_text())
    cmd = [sys.executable, "main.py"]
    for key, value in stored.items():
        if key not in VALID_KEYS or key in SKIP_KEYS or value is None:
            continue
        if key in FLAG_KEYS:
            if value:
                cmd.append(f"--{key}")
            continue
        cmd += [f"--{key}", str(value)]
    cmd += ["--ordering", ordering, "--base_path", str(out_dir),
            "--pcap_base_path", str(REPO / "Pcap")]
    return cmd


def run_one(job: tuple[list[str], Path]) -> tuple[Path, int]:
    cmd, out_dir = job
    if (out_dir / "summary.json").exists():
        return out_dir, 0
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with open(out_dir / "stdout.txt", "w") as log:
        rc = subprocess.call(cmd, cwd=CODE_DIR, stdout=log, stderr=subprocess.STDOUT, env=env)
    print(f"[{'ok' if rc == 0 else 'FAIL'}] {out_dir.relative_to(STEP7_RESULTS)}", flush=True)
    return out_dir, rc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orderings", nargs="+", default=["trace_source", "trace_destination"])
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--only", default=None, help="Substring filter on the step6 leaf path")
    parser.add_argument("--tag", default=None, help="Output folder name override (single ordering only)")
    opts = parser.parse_args()

    jobs = []
    for ordering in opts.orderings:
        folder = opts.tag or f"ordering_{ordering}"
        for args_json in sorted(STEP6_RESULTS.glob("mode_*/trace_*/**/args.json")):
            leaf = args_json.parent.relative_to(STEP6_RESULTS)
            if opts.only and opts.only not in str(leaf):
                continue
            out_dir = STEP7_RESULTS / folder / leaf
            jobs.append((build_command(args_json, ordering, out_dir), out_dir))

    print(f"{len(jobs)} runs, {opts.workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        results = list(pool.map(run_one, jobs))
    failed = [str(p) for p, rc in results if rc != 0]
    print(f"done: {len(results) - len(failed)} ok, {len(failed)} failed", flush=True)
    for p in failed:
        print("  FAILED", p, flush=True)


if __name__ == "__main__":
    main()
