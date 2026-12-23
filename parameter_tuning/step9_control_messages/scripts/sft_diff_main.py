"""Run the unmodified simulator and, at every LTI, compare the SFT before and after the
speculative step. Usage (from code/): python sft_diff_main.py <out_csv> <main.py arguments...>"""
import sys, csv, atexit
out_csv = sys.argv[1]
sys.argv = ["main.py"] + sys.argv[2:]
sys.path.insert(0, ".")
import main as sim_main
from simulation.speculativereactive import SpeculativeReactiveSimulation as Sim

rows = []
def entries(tbl, spec=None):
    if len(tbl) == 0:
        return set()
    t = tbl
    if spec is not None and "is_speculative" in t.columns:
        t = t[t["is_speculative"].astype(bool) == spec]
    elif spec:
        return set()
    return set(zip(t["Source"], t["Destination"]))

orig = Sim._perform_speculative_learning
def step(self, dataset, value):
    before_all, before_spec = entries(self.switch_table), entries(self.switch_table, True)
    n0 = self.data_collector.total_speculative_flows
    orig(self, dataset, value)
    after_all, after_spec = entries(self.switch_table), entries(self.switch_table, True)
    rows.append({
        "sim_time": float(value.iloc[self.packet_counter].iloc[0]),
        "issued": self.data_collector.total_speculative_flows - n0,   # what the simulator counts
        "spec_before": len(before_spec), "spec_after": len(after_spec),
        "new_entries": len(after_all - before_all),                   # not in the SFT before this step
        "removed_entries": len(before_all - after_all),               # in the SFT before, gone after
        "kept_spec": len(after_spec & before_all),                    # re-issued but already present
    })
Sim._perform_speculative_learning = step

def dump():
    if rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
atexit.register(dump)
sim_main.main()
