#!/bin/bash
# Step 8: per-LTI wall-clock time of the learner alone (Bandit, PPO, DQN).
# Replays the step-5 overhead configurations with timers wrapped around the learner
# calls (scripts/timed_main.py); the simulator code itself is not modified.
# Each run is single-threaded and pinned to one core. Run the three one after another
# on the same core (default) so that the timings are comparable.
#   usage: run_step8.sh [core]        (default core: 8)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PY="${PYTHON:-$REPO/venv/bin/python}"
CORE="${1:-8}"
OUT="$REPO/results/step8_per_lti_timing"
cd "$REPO/code"
for m in bandit ppo dqn; do
  src="$REPO/parameter_tuning/step5_overhead_analysis/memory_and_cpu/speculativereactive_$m/args.json"
  mkdir -p "$OUT/$m"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c "$CORE" \
    "$PY" "$HERE/timed_main.py" "$OUT/$m/lti_timing.csv" $("$PY" "$HERE/_args.py" "$src") \
    --base_path "$OUT/$m" --pcap_base_path "$REPO/Pcap" > "$OUT/$m/stdout.txt" 2>&1
  cp "$OUT/$m/lti_timing.csv" "$HERE/../results/lti_timing_$m.csv"
  echo "[ok] $m"
done
"$PY" "$HERE/summarize_step8.py"
