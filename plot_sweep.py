import json, os
import numpy as np
import matplotlib.pyplot as plt

DIR = "/content/drive/MyDrive/marl_results/sweep"
data = json.load(open(os.path.join(DIR, "sweep_summary.json")))
data = sorted(data, key=lambda d: d["penalty"], reverse=True)  # 0 → -20

pens = [int(d["penalty"]) for d in data]
succ = [d["success_mean"] * 100 for d in data]
std = [d["success_std"] * 100 for d in data]
solo = [d["solo_mean"] for d in data]
to = [d["timeout_mean"] for d in data]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

ax = axes[0]
ax.errorbar(range(len(pens)), succ, yerr=std, marker="o", capsize=4, color="tab:green")
ax.set_xticks(range(len(pens))); ax.set_xticklabels(pens)
ax.set_xlabel("solo_penalty"); ax.set_ylabel("Final-100 success (%)")
ax.set_title("Success vs solo penalty (10 seeds)")
ax.set_ylim(-5, 105)

ax = axes[1]
x = np.arange(len(pens))
ax.bar(x, succ, color="tab:green", label="success")
ax.bar(x, solo, bottom=succ, color="tab:orange", label="solo")
ax.bar(x, to, bottom=np.array(succ) + np.array(solo), color="tab:red", label="timeout")
ax.set_xticks(x); ax.set_xticklabels(pens)
ax.set_xlabel("solo_penalty"); ax.set_ylabel("Episodes in final 100 (mean)")
ax.set_title("Outcome composition vs penalty")
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(DIR, "sweep.png"), dpi=150)
plt.show()
