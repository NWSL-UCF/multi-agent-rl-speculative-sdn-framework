"""Summarise step 9: Packet-In counts and speculative installs/removals per trace."""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve()
RES = HERE.parents[1] / "results"
STEP7 = HERE.parents[3] / "results" / "step7_causal_ordering_experiment" / "ordering_trace_source"
rows = []
for t in (1, 2, 3):
    d = pd.read_csv(RES / f"sft_diff_trace_{t}.csv")
    row = dict(trace=f"trace_{t}", learning_steps=len(d), speculative_installs_issued=int(d.issued.sum()),
               new_entries=int(d.new_entries.sum()), removed_entries=int(d.removed_entries.sum()))
    for mode, col in (("mode_reactive", "packet_in_reactive"), ("mode_speculativereactive", "packet_in_spec_reactive")):
        p = STEP7 / mode / f"trace_{t}" / ("seed_101/summary.json" if "spec" in mode else "summary.json")
        row[col] = json.loads(p.read_text())["total_misses"] if p.exists() else None
    rows.append(row)
t = pd.DataFrame(rows)
num = t.drop(columns="trace")
t = pd.concat([t, pd.DataFrame([{"trace": "all", **num.sum().to_dict()}]),
               pd.DataFrame([{"trace": "average", **num.mean().round(1).to_dict()}])], ignore_index=True)
for c in ("issued", "new", "removed"):
    src = {"issued": "speculative_installs_issued", "new": "new_entries", "removed": "removed_entries"}[c]
    t[f"{c}_per_step"] = (t[src] / t["learning_steps"]).round(1)
t.to_csv(RES / "summary.csv", index=False)
print(t.to_string(index=False))
