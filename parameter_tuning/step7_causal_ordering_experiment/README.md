# Step 7: evaluation window with the trace-based ordering built from past traffic

Repeats the step-6 evaluation (seconds 200-400, M=50, cold start, tuned parameters) with
a trace-based ordering that uses only traffic before the window: flows already seen are
ordered by first arrival, the remaining catalog flows by source address
(`trace_source`) or by destination address (`trace_destination`).

- `scripts/run_step7.py` runs all modes for both orderings; raw output goes to
  `results/step7_causal_ordering_experiment/` at the repository root (not tracked).
- `scripts/aggregate_and_plot_step7.py` aggregates the runs and draws the plots in `plots/`.
- `scripts/collect_results.py` copies the per-run result files into `results/` here.
- `results/ordering_trace_source/` and `results/ordering_trace_destination/` hold, per
  mode and trace (and seed), `summary.json`, `lti_metrics.csv`, `args.json` and
  `environments.json`, plus the aggregate per mode. The time-averaged hit rate of a mode
  is `average_hitrate_per_lti` in its `summary.json`.
