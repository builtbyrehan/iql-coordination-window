import numpy as np
import json, os
from train import run_group

RESULTS_DIR = "/content/drive/MyDrive/marl_results/sweep"
PENALTIES = [0.0, -1.0, -2.0, -5.0, -10.0, -20.0]
SEEDS = list(range(10))   # was list(range(5))

def run_or_load(pen, seed):
    fname = os.path.join(RESULTS_DIR, f"pen{abs(int(pen))}_seed{seed}.json")
    if os.path.exists(fname):
        return json.load(open(fname))
    r = run_group("A", seed, solo_penalty=pen, save_dir=None)
    with open(fname, "w") as f:
        json.dump(r, f)
    return r

if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary = []
    for pen in PENALTIES:
        succ, to, solo = [], [], []
        for s in SEEDS:
            r = run_or_load(pen, s)
            succ.append(np.mean(r["successes"][-100:]))
            last = r["outcomes"][-100:]
            to.append(last.count("timeout"))
            solo.append(last.count("solo"))
        row = {
            "penalty": pen,
            "success_mean": float(np.mean(succ)),
            "success_std": float(np.std(succ)),
            "timeout_mean": float(np.mean(to)),
            "solo_mean": float(np.mean(solo)),
        }
        summary.append(row)
        print(f"penalty={pen:6.1f}: success={row['success_mean']:.3f}±{row['success_std']:.2f} "
              f"| timeout={row['timeout_mean']:.0f}/100 | solo={row['solo_mean']:.0f}/100")
    with open(os.path.join(RESULTS_DIR, "sweep_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved:", os.path.join(RESULTS_DIR, "sweep_summary.json"))
