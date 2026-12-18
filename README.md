# Reward-Shaping Sensitivity and Failure Modes of Independent Q-Learning in Cooperative MARL

A controlled mini-project studying whether **Independent Q-Learning (IQL)** can learn genuine simultaneous coordination in a tightly-coupled cooperative Multi-Agent Reinforcement Learning (MARL) task, and how reward shaping (`solo_penalty`) governs the resulting failure modes.

> **Full write-up:** See [`report.md`](report.md) for the complete methodology, per-seed analysis, and discussion.

---

## Research Question

> **Can Independent Q-Learning learn simultaneous coordination when two agents must reach a goal together, and how does the magnitude of a solo-arrival penalty change whether agents coordinate, rush in alone, or avoid the goal entirely?**

---

## Key Findings

1. **Non-monotonic coordination window (phase transition):** IQL succeeds (~88–90%) **only** inside a narrow penalty window (`solo_penalty` between `-2` and `-5`).
2. **Two distinct failure modes bound the window:**
   - **Mild penalties (`0` to `-1`) → Solo-rushing equilibrium:** Ending the episode alone is cheap, so agents race to the goal separately (77.8–100% solo failures, 0–22.2% success).
   - **Harsh penalties (`-10` to `-20`) → Goal-avoidance timeout trap:** Approaching the goal alone is punished so heavily that Q-values become poisoned and agents stall until the 200-step timeout (63.7–83.4% timeouts, 0–10.8% success).
3. **Boundary bimodality at `-10`:** 8/10 seeds fall fully into the timeout trap (0% success), while 2/10 partially escape (86% and 22% success).
4. **Centralized credit assignment buys robustness:** A centralized joint-action Q-learner stays robust across both regimes (**93.8 ± 3.7%** at `-2`; **97.7 ± 2.1%** at `-10`), showing that centralized learning solves reward-shaping fragility, not just peak performance.

---

## Environment & Task Design

- **Grid:** 6×6 (`0..5`)
- **Agents:** 2 agents
  - Agent 1 starts at `(0, 0)` (10 steps from goal)
  - Agent 2 starts at `(5, 0)` (5 steps from goal)
- **Goal:** `(5, 5)`
- **Actions (5 per agent):** `Up`, `Down`, `Left`, `Right`, `Stay` (out-of-bounds moves leave position unchanged)
- **Observation:** Full joint state `[r1, c1, r2, c2]` (flattened to `0..1295`)
- **Rewards & Termination:**
  - `-1` per step
  - `+10` if **both** agents are at `(5, 5)` in the same step → **success**
  - `solo_penalty` if **exactly one** agent is at `(5, 5)` → immediate termination (**solo failure**)
  - Timeout at `max_steps = 200` → **timeout failure**

**Solvability check:** A deterministic scripted wait-then-enter policy solves the task in the optimal **10 steps** with return **+1.0** (9 × −1 + 10). Thus, IQL failures are algorithmic, not environmental.

---

## Experimental Configurations

10 random seeds per configuration, 2000 episodes each (`α = 0.1`, `γ = 0.95`, `ε: 1.0 → 0.05` linear decay over 1000 episodes).

| Group | Algorithm | `solo_penalty` | Purpose |
|---|---|---:|---|
| **A** | Independent Q-Learning (IQL) | `-10` | Harsh-penalty baseline |
| **B** | Independent Q-Learning (IQL) | `-1` | Mild-penalty ablation |
| **C** | Centralized Joint-Action Q (25 joint actions) | `-10` | Centralized upper bound |
| **Sweep** | Independent Q-Learning (IQL) | `0, -1, -2, -5, -10, -20` | Phase diagram across reward shaping |

---

## Results (Final-100 Episodes, 10 Seeds)

### 1. Three-Configuration Comparison

| Group | Configuration | Success (mean ± std) | Return (mean ± std) | Success /100 | Solo /100 | Timeout /100 |
|---|---|---:|---:|---:|---:|---:|
| **A** | IQL, `solo_penalty = -10` | 0.108 ± 0.273 | −156.11 ± 53.60 | 10.8 | 25.5 | 63.7 |
| **B** | IQL, `solo_penalty = -1` | 0.222 ± 0.088 | −19.90 ± 4.21 | 22.2 | 77.8 | 0.0 |
| **C** | Centralized Q, `solo_penalty = -10` | 0.977 ± 0.021 | −1.83 ± 2.35 | 97.7 | 2.3 | 0.0 |

### 2. Penalty Sweep (IQL)

| `solo_penalty` | Success (mean ± std) | Timeout /100 | Solo /100 | Regime |
|---:|---:|---:|---:|---|
| `0` | 0.000 ± 0.000 | 0.0 | 100.0 | Pure solo-rushing |
| `-1` | 0.222 ± 0.084 | 0.0 | 77.8 | Mostly solo-rushing |
| **`-2`** | **0.877 ± 0.048** | **0.0** | **12.3** | **Coordination window** |
| **`-5`** | **0.898 ± 0.028** | **0.0** | **10.2** | **Coordination window** |
| `-10` | 0.108 ± 0.259 | 63.7 | 25.5 | Unstable boundary / timeout trap (bimodal) |
| `-20` | 0.000 ± 0.000 | 83.4 | 16.6 | Goal-avoidance timeout trap |

### 3. Centralized Baseline Robustness

| Setting | Success (mean ± std, 10 seeds) |
|---|---:|
| Centralized Q, `solo_penalty = -2` | 0.938 ± 0.037 |
| Centralized Q, `solo_penalty = -10` | 0.977 ± 0.021 |

---

## Figures

### Learning Curves & Final Success (Groups A, B, C)
![Learning curves and final success](results.png)

### Final-100 Outcome Composition (Groups A, B, C)
![Final-100 outcome composition](outcomes.png)

### Penalty Sweep Phase Diagram
![Penalty sweep phase diagram](sweep.png)

---

## Repository Structure

```text
.
├── env.py              # CoopGridWorld: 6×6 simultaneous-arrival environment
├── agents.py           # IQLAgent, CentralizedQAgent, state_to_idx
├── train.py            # Training & logging for Groups A, B, C
├── sweep.py            # 6-penalty × 10-seed sweep (resume-safe)
├── plot.py             # Generates results.png and outcomes.png
├── plot_sweep.py       # Generates sweep.png
├── report.md           # Full technical report
├── README.md           # This file
├── requirements.txt    # numpy, matplotlib, pandas
├── results.png         # Figure 1: A/B/C learning curves & final success
├── outcomes.png        # Figure 2: A/B/C outcome breakdown
└── sweep.png           # Figure 3: penalty sweep phase diagram




```

---

## Setup & Reproducibility

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run experiments

```bash
# Train Groups A, B, C across 10 seeds
python train.py A 0,1,2,3,4,5,6,7,8,9
python train.py B 0,1,2,3,4,5,6,7,8,9
python train.py C 0,1,2,3,4,5,6,7,8,9

# Run the 6-penalty sweep (resume-safe: skips completed seeds)
python sweep.py

# Generate figures
python plot.py
python plot_sweep.py
```

> **Path note:** In Colab, results were saved to `/content/drive/MyDrive/marl_results/`. For local VS Code runs, update `RESULTS_DIR` / `save_dir` to `marl_results` (relative path) in `train.py`, `sweep.py`, `plot.py`, and `plot_sweep.py`.

### 3. Quick sanity check

```bash
python -c "from env import CoopGridWorld; from agents import IQLAgent, CentralizedQAgent, state_to_idx; e = CoopGridWorld(); print('Initial obs:', e.reset()); print('Environment OK')"
```

---

## Methodological Notes & Limitations

- **Lenient Q-learning ablation:** We initially tested Lenient Q-learning (update only if `target > Q(s,a)`). With zero-initialized Q-tables and negative step rewards (`-1`), no updates ever trigger (`target < 0 = Q_init`), leading to 100% timeouts. It is unsuitable for negative-reward trap environments and was replaced by the solo-penalty sweep.
- **Full joint observation:** Both agents observe `[r1, c1, r2, c2]`. Therefore, Group C is a **centralized joint-action controller**, not a CTDE method; partial observability would be required to study the information advantage of a centralized critic.
- **Scale:** Tabular Q-learning on a 6×6 grid (1,296 joint states, 5 actions per agent). Natural extensions include partial observability + tabular CTDE, neural function approximation (DQN/PPO), larger grids, and explicit communication channels.

---

## References

- Tan, M. (1993). *Multi-agent reinforcement learning: Independent vs. cooperative agents*. ICML.
- Lauer, M., & Riedmiller, M. (2000). *An algorithm for distributed reinforcement learning in cooperative multi-agent systems*. ICML.
- Rashid, T., et al. (2018). *QMIX: Monotonic value function factorisation for deep multi-agent reinforcement learning*. ICML.