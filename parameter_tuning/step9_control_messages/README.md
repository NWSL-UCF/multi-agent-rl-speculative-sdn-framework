# Step 9: control-message counts

Counts the control messages in the evaluation window (seconds 200-400, three traces, M=50)
for the Bandit with the trace-based ordering of step 7.

- `scripts/sft_diff_main.py` runs the unmodified simulator and compares the SFT before and
  after every speculative step: `issued` is what the simulator installs (it re-issues the
  retained entries every LTI), `new_entries` are entries that were not in the SFT before
  the step, `removed_entries` are entries that were there before and are gone after.
- `scripts/run_step9.sh` replays the three step-7 Bandit runs and writes
  `results/sft_diff_trace_<n>.csv` and `results/summary.csv`. It needs the step-7 raw
  results (`results/step7_causal_ordering_experiment/`) for the run arguments and for the
  Packet-In counts (`total_misses` of Reactive and Speculative+Reactive).

The runs are deterministic. Raw run output goes to `results/step9_control_messages/` at
the repository root (not tracked).
