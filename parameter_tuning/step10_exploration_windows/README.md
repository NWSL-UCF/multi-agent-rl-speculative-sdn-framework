# Step 10: effect of exploration across evaluation windows

Repeats the evaluation of step 7 on six 200 s windows of each trace (starting at 200,
400, 600, 800, 3600 and 7200 s) for Reactive, the frequency heuristic, and the
Combinatorial Bandit with the tuned exploration constant (c = 0.5) and without
exploration (c = 0). Every run is a cold start with the trace-based ordering built from
the traffic before its window.

- `scripts/run_step10.py` runs everything; raw output goes to
  `results/step10_exploration_windows/` at the repository root (not tracked).
- `scripts/aggregate_and_plot_step10.py` writes `exploration_windows_results.csv` / `.md`
  and `plots/exploration_windows_hitrate.pdf`.
- `scripts/collect_results.py` copies the per-run result files into `results/` here.
- `results/window_<start>/mode_<policy>/` holds `summary.json`, `lti_metrics.csv`,
  `args.json` and `environments.json` per trace, plus the aggregate per policy.

The column `time_avg_hit_rate` of the results table is the value reported in the paper.
