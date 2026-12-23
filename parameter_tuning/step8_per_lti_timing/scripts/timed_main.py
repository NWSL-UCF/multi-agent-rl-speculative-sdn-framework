"""Run the unmodified simulator with timers around the per-LTI learner calls.

Usage (from code/; see run_step8.sh): python timed_main.py <out_csv> <main.py arguments...>
Nothing in the simulator is changed; the methods are wrapped at run time.
"""
import sys, time, csv, atexit
out_csv = sys.argv[1]
sys.argv = ["main.py"] + sys.argv[2:]
sys.path.insert(0, ".")
import main as sim_main
from simulation.speculativereactive import SpeculativeReactiveSimulation as Sim

rows, cur = [], {}
pc = time.perf_counter

def timed(obj, name, key):
    fn = getattr(obj, name)
    def wrapper(*a, **k):
        t = pc()
        try:
            return fn(*a, **k)
        finally:
            cur[key] = cur.get(key, 0.0) + pc() - t
    setattr(obj, name, wrapper)

orig_init = Sim.__init__
def init(self, *a, **k):
    orig_init(self, *a, **k)
    for n in ("select_actions", "convert_actions_to_binary", "store_transitions", "learn", "decay_epsilon_for_all_agents"):
        timed(self.learner, n, "learner_s")
    timed(self, "_install_speculative_flows", "install_s")
    timed(self.reward_function, "calculate_rewards", "reward_s")
Sim.__init__ = init

orig_step = Sim._perform_speculative_learning
state = {"prev_sim": None, "prev_wall": pc()}
def step(self, dataset, value):
    sim_now = float(value.iloc[self.packet_counter].iloc[0])
    cur.clear()
    t = pc()
    orig_step(self, dataset, value)
    end = pc()
    rows.append({
        "sim_time": sim_now,
        "lti_len_s": (sim_now - state["prev_sim"]) if state["prev_sim"] is not None else float("nan"),
        "decision_step_s": end - t,
        "learner_s": cur.get("learner_s", 0.0),
        "install_s": cur.get("install_s", 0.0),
        "reward_s": cur.get("reward_s", 0.0),
        "wall_since_prev_s": end - state["prev_wall"],
    })
    state["prev_sim"], state["prev_wall"] = sim_now, end
Sim._perform_speculative_learning = step

def dump():
    if rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
atexit.register(dump)
sim_main.main()
