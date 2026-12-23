# Step 8: per-LTI time of the learner

Measures the wall-clock time the learner alone needs in every LTI (action selection and
learning update), separately from trace replay, reward computation and flow management.

- `scripts/timed_main.py` runs the unmodified simulator with timers wrapped around the
  learner calls, the speculative installation and the reward computation.
- `scripts/run_step8.sh [core]` replays the step-5 overhead configurations (trace 1,
  seconds 0-200, M=50, LTI=0.1 s) for Bandit, PPO and DQN, single-threaded and pinned to
  one core, and writes `results/lti_timing_<method>.csv` and `results/summary.csv`.
- `scripts/plot_resource_overhead.py` draws `plots/resource_overhead.pdf`: RSS and peak
  RSS from step 5, and the per-LTI learner time from this step.

Wall-clock times vary slightly from run to run and with the core used. The files in
`results/` are the ones used for the figure in the paper. Raw run output goes to
`results/step8_per_lti_timing/` at the repository root (not tracked).
