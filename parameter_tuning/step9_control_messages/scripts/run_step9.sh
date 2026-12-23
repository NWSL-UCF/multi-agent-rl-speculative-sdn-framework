#!/bin/bash
# Step 9: control-message counts in the evaluation window (seconds 200-400).
# Replays the step-7 Bandit runs (trace-based ordering, source variant) and compares the
# SFT before and after every speculative step (scripts/sft_diff_main.py); the simulator
# code itself is not modified. The Packet-In counts are the total_misses of the step-7
# summaries (mode_reactive and mode_speculativereactive).
#   usage: run_step9.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PY="${PYTHON:-$REPO/venv/bin/python}"
SRC="$REPO/results/step7_causal_ordering_experiment/ordering_trace_source"
OUT="$REPO/results/step9_control_messages"
cd "$REPO/code"
for t in 1 2 3; do
  mkdir -p "$OUT/trace_$t"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$PY" "$HERE/sft_diff_main.py" "$OUT/trace_$t/sft_diff.csv" \
    $("$PY" "$HERE/_args.py" "$SRC/mode_speculativereactive/trace_$t/seed_101/args.json") \
    --base_path "$OUT/trace_$t" --pcap_base_path "$REPO/Pcap" > "$OUT/trace_$t/stdout.txt" 2>&1 &
done
wait
for t in 1 2 3; do cp "$OUT/trace_$t/sft_diff.csv" "$HERE/../results/sft_diff_trace_$t.csv"; done
"$PY" "$HERE/summarize_step9.py"
