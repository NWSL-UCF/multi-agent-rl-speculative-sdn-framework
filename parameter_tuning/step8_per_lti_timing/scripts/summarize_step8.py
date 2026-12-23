"""Summarise the per-LTI timings of step 8 into results/summary.csv."""
from pathlib import Path
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
COMPONENTS = [("learner_s", "learner (action selection + update)"), ("install_s", "speculative installation"),
              ("reward_s", "reward computation"), ("decision_step_s", "complete per-LTI step")]
rows = []
for m in ["bandit", "ppo", "dqn"]:
    d = pd.read_csv(RES / f"lti_timing_{m}.csv").iloc[1:]  # the first row has no preceding interval
    for col, name in COMPONENTS:
        ms = d[col] * 1000
        rows.append(dict(method=m, component=name, ltis=len(d), median_ms=round(ms.median(), 1),
                         p95_ms=round(ms.quantile(.95), 1), p99_ms=round(ms.quantile(.99), 1),
                         max_ms=round(ms.max(), 1), total_s=round(d[col].sum(), 1),
                         exceed_100ms=int((d[col] > 0.1).sum())))
t = pd.DataFrame(rows)
t.to_csv(RES / "summary.csv", index=False)
print(t.to_string(index=False))
