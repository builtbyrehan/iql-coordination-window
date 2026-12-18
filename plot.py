import numpy as np
import json, os, glob
import matplotlib.pyplot as plt

RESULTS_DIR = "/content/drive/MyDrive/marl_results"

def load_group(group):
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, f"{group}_seed*.json")))
    return [json.load(open(f)) for f in files]

def moving_avg(x, w=50):
    return np.convolve(x, np.ones(w)/w, mode='valid')

def main():
    groups = ["A", "B", "C"]
    colors = {"A": "tab:red", "B": "tab:orange", "C": "tab:blue"}
    labels = {
        "A": "IQL, solo_penalty=-10",
        "B": "IQL, solo_penalty=-1",
        "C": "Centralized Q",
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    for g in groups:
        runs = load_group(g)
        if not runs:
            continue
        rets = np.array([moving_avg(np.array(r["returns"])) for r in runs])
        succ = np.array([moving_avg(np.array(r["successes"], dtype=float)) for r in runs])
        n = min(rets.shape[1], succ.shape[1])
        xs = np.arange(n)

        axes[0].plot(xs, rets[:, :n].mean(0), color=colors[g], label=labels[g])
        axes[0].fill_between(xs,
                             rets[:, :n].mean(0) - rets[:, :n].std(0),
                             rets[:, :n].mean(0) + rets[:, :n].std(0),
                             color=colors[g], alpha=0.2)
        axes[1].plot(xs, succ[:, :n].mean(0), color=colors[g], label=labels[g])
        axes[1].fill_between(xs,
                             succ[:, :n].mean(0) - succ[:, :n].std(0),
                             succ[:, :n].mean(0) + succ[:, :n].std(0),
                             color=colors[g], alpha=0.2)

    axes[0].set_title("Smoothed return (mean ± std, 10 seeds)")
    axes[0].set_xlabel("Episode"); axes[0].set_ylabel("Return")
    axes[0].legend()
    axes[1].set_title("Success rate (mean ± std, 10 seeds)")
    axes[1].set_xlabel("Episode"); axes[1].set_ylabel("Success rate")
    axes[1].legend()

    final_means, final_stds = [], []
    for g in groups:
        runs = load_group(g)
        vals = [np.mean(r["successes"][-100:]) for r in runs] if runs else [0]
        final_means.append(np.mean(vals)); final_stds.append(np.std(vals))
    axes[2].bar(groups, final_means, yerr=final_stds, capsize=5,
                color=[colors[g] for g in groups])
    axes[2].set_title("Final-100 success rate (10 seeds)")
    axes[2].set_ylim(0, 1.1)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "results.png"), dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
