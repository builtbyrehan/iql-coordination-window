# Reward-Shaping Sensitivity and Failure Modes of Independent Q-Learning in a Tightly-Coupled Cooperative MARL Task

**Author:** [Your Name]  
**Date:** [Month Year]  
**Code & Data:** [GitHub Repository Link]  
**Environment:** Custom 6×6 Cooperative Grid-World (Python, NumPy, Matplotlib, Pandas)

---

## Abstract

We investigate whether Independent Q-Learning (IQL) can learn to coordinate in a tightly-coupled cooperative Multi-Agent Reinforcement Learning (MARL) task where two agents must reach a goal **simultaneously**, and we characterize how reward shaping affects learning outcomes. Using a controlled 6×6 grid-world that is provably solvable in 10 steps by a scripted wait-then-enter policy, we compare IQL under varying solo-arrival penalties against a centralized joint-action Q-learning upper bound across 10 random seeds.

Our main finding is a **non-monotonic coordination window (phase transition)**: IQL coordinates at 87.7–89.8% final success *only* within a narrow penalty window (`solo_penalty` between −2 and −5). Outside this window, independent learning collapses into two distinct failure modes:
1. **Mild penalties (0 to −1):** a *solo-rushing equilibrium* (77.8–100% solo failures, 0–22.2% success).
2. **Harsh penalties (−10 to −20):** a *goal-avoidance timeout trap* (63.7–83.4% timeouts, 0–10.8% success).

In contrast, centralized joint-action Q-learning remains robust across penalty settings (93.8 ± 3.7% at −2; 97.7 ± 2.1% at −10, 10 seeds). The results demonstrate that centralized credit assignment provides robustness to reward-shaping sensitivity, not merely higher peak performance, while independent learners are trapped by non-stationarity and credit-assignment ambiguity.

---

## 1. Research Question & Motivation

In single-agent reinforcement learning, an agent interacts with a stationary environment. In Multi-Agent Reinforcement Learning (MARL), multiple agents learn simultaneously in a shared environment. From the perspective of any individual independent learner, the environment becomes **non-stationary** because other agents are constantly updating their policies. Furthermore, under a shared team reward, **credit assignment** is ambiguous: when an episode ends in success or failure, an individual agent cannot easily tell whether its own action caused the outcome.

We ask a concrete, testable question:

> **Can Independent Q-Learning learn genuine simultaneous coordination in a tightly-coupled cooperative task, and how does the magnitude of a failure penalty govern the resulting failure modes?**

Specifically, we test whether altering a single reward parameter—the penalty for arriving at the goal alone—changes whether independent learners coordinate, rush in alone, or avoid the goal entirely.

---

## 2. Environment Design & Solvability Verification

### 2.1 Grid-World Specification (`env.py`)
- **Grid size:** 6×6 (coordinates `0..5`).
- **Agents:** 2 agents. Agent 1 starts at `(0, 0)`; Agent 2 starts at `(5, 0)`.
- **Goal:** `(5, 5)`. Manhattan distances are 10 steps for Agent 1 and 5 steps for Agent 2.
- **Action space:** 5 discrete actions per agent: `Up (-1,0)`, `Down (1,0)`, `Left (0,-1)`, `Right (0,1)`, `Stay (0,0)`. Out-of-bounds moves leave the agent in place.
- **Observation space:** Each agent observes the full joint state `[r1, c1, r2, c2]` (flattened to a single integer index in `0..6^4 - 1`).
- **Step reward:** `-1` per step.
- **Termination & outcome rules (after simultaneous joint action step):**
  - **Success:** Both agents are at `(5,5)` in the same step → terminal reward `+10`.
  - **Solo failure:** Exactly one agent is at `(5,5)` → immediate termination with `solo_penalty`.
  - **Timeout:** Episode reaches `max_steps = 200` without success or solo arrival → terminal reward `-1` for that step.

### 2.2 Early Design Flaw & Fix (Trivial Solvability)
In the initial prototype, arriving alone did not terminate the episode; Agent 2 simply reached `(5,5)` at step 5 and used the `Stay` action until Agent 1 arrived at step 10. Under this loose condition, IQL trivially achieved 100% success (final-100 return −0.56), proving the task was not genuinely coupled.

We fixed this by enforcing **simultaneous arrival**: if one agent is at the goal without the other at the end of a step, the episode ends immediately as a failure (`solo_penalty`). This turned waiting into an explicit coordination requirement.

### 2.3 Solvability Proof (Scripted Policy)
To verify the fixed task is solvable and not an impossible environment, we evaluated a deterministic scripted policy:
- Agent 1 greedily moves toward `(5,5)` (10 steps).
- Agent 2 moves to `(5,4)`, waits until Agent 1 is adjacent, and enters `(5,5)` simultaneously.

**Result:** `success = True`, `steps = 10`, `return = +1.0` (9 × −1 + 10 = +1.0).
Because a trivial optimal joint policy exists, any failure of IQL is an **algorithmic failure**, not an unsolvable task.

---

## 3. Algorithms & Experimental Protocol

### 3.1 Independent Q-Learning (IQL)
Each agent maintains its own tabular Q-function `Q_i(s, a)` indexed by the observed state and 5 actions, updating using the shared reward:

`Q_i(s, a) ← Q_i(s, a) + α [r + γ max_a' Q_i(s', a') − Q_i(s, a)]`

Exploration uses ε-greedy with linear decay.

### 3.2 Centralized Joint-Action Q-Learning (Upper Bound)
A single tabular Q-learner selects among the `5 × 5 = 25` joint actions using the joint state, receiving the shared reward. This is the **centralized joint-action controller upper bound**, which eliminates independent credit-assignment ambiguity.

### 3.3 Methodological Note: Why Lenient Q-Learning Was Replaced
We initially tested **Lenient Q-Learning** (Lauer & Riedmiller) as a targeted fix for coordination traps: update `Q(s,a)` only if `target > Q(s,a)`. However, with zero-initialized Q-tables and negative per-step rewards (`-1`), the target satisfies `target = -1 + γ max Q < 0 = Q_init`, so **no update condition ever triggers**. Agents remained stuck on action 0 (Up) until timeout (0% success, 100% timeout).

Lenient Q-learning is designed for positive-reward opponent non-stationarity, not zero-initialized negative-reward trap environments. We documented this technical failure and replaced it with a controlled **solo-penalty ablation**.

### 3.4 Hyperparameters & Protocol
| Parameter | Value |
|---|---|
| Learning rate α | 0.1 |
| Discount factor γ | 0.95 |
| ε decay | 1.0 → 0.05 linearly over 1000 episodes |
| Episodes per run | 2000 |
| Max steps per episode | 200 |
| Seeds | 10 random seeds per configuration |
| Metrics (final 100 episodes) | Mean return, success rate, outcome breakdown (success / solo / timeout) |

---

## 4. Results

### 4.1 Three-Configuration Comparison: Two Failure Regimes
We first compared three configurations across 10 seeds (final-100 episodes):

| Group | Configuration | Success (mean ± std) | Return (mean ± std) | Success /100 | Solo /100 | Timeout /100 |
|---|---|---:|---:|---:|---:|---:|
| **A** | IQL, `solo_penalty = -10` | 0.108 ± 0.273 | −156.11 ± 53.60 | 10.8 | 25.5 | 63.7 |
| **B** | IQL, `solo_penalty = -1` | 0.222 ± 0.088 | −19.90 ± 4.21 | 22.2 | 77.8 | 0.0 |
| **C** | Centralized Joint-Action Q, `-10` | 0.977 ± 0.021 | −1.83 ± 2.35 | 97.7 | 2.3 | 0.0 |

![Learning curves and final success](results.png)
*Figure 1: Smoothed return, success rate, and final-100 success rate across 10 seeds for Groups A, B, and C.*

![Final-100 outcome composition](outcomes.png)
*Figure 2: Final-100 outcome composition (success / solo / timeout) for Groups A, B, and C.*

- **Centralized Q (C)** climbs sharply around episodes 1000–1250 (as ε finishes decaying) and stabilizes at 97.7% success, return −1.83.
- **IQL harsh penalty (A)** shows wide variance (std 0.273) and collapses into timeouts (63.7%) and solo failures (25.5%), return −156.11.
- **IQL mild penalty (B)** learns to end episodes without timing out (0% timeout, return −19.90), but 77.8% end in solo arrival rather than coordination.

### 4.2 Penalty Sweep: The Coordination Window
We swept `solo_penalty ∈ {0, -1, -2, -5, -10, -20}` with 10 seeds per penalty (2000 episodes each):

| `solo_penalty` | Success (mean ± std) | Timeout /100 | Solo /100 | Regime |
|---:|---:|---:|---:|---|
| 0 | 0.000 ± 0.000 | 0.0 | 100.0 | Pure solo-rushing |
| −1 | 0.222 ± 0.084 | 0.0 | 77.8 | Mostly solo-rushing |
| **−2** | **0.877 ± 0.048** | **0.0** | **12.3** | **Coordination window** |
| **−5** | **0.898 ± 0.028** | **0.0** | **10.2** | **Coordination window** |
| −10 | 0.108 ± 0.259 | 63.7 | 25.5 | Unstable boundary / timeout trap |
| −20 | 0.000 ± 0.000 | 83.4 | 16.6 | Goal-avoidance timeout trap |

![Penalty sweep phase diagram](sweep.png)
*Figure 3: Success vs. solo penalty (mean ± std, 10 seeds) and final-100 outcome composition.*

The curve is a pronounced **inverted-U**. IQL is *not* universally incapable of coordination; it succeeds at ~88–90% inside a narrow reward-shaping window (−2 to −5), and fails on both sides. Group A at −10 (0.108 ± 0.273, 63.7 timeout / 25.5 solo) reproduces the sweep at −10 (0.108 ± 0.259, 63.7 / 25.5) almost exactly, confirming internal consistency.

### 4.3 Robustness of Centralized Q-Learning
We evaluated Centralized Joint-Action Q across the coordination window and the harsh-penalty regime, 10 seeds each:
- **Centralized Q at −2:** **0.938 ± 0.037** final success.
- **Centralized Q at −10:** **0.977 ± 0.021** final success.

Centralized learning stays high (93.8–97.7%) across both settings, whereas IQL drops from 87.7% at −2 to 10.8% at −10.

---

## 5. Failure Analysis & Mechanism

### 5.1 Solo-Rushing Equilibrium (Mild Penalties: 0 to −1)
When `solo_penalty` is `0` or `-1`, ending the episode by arriving alone yields at most −1 on the terminal step, far better than stalling for 200 steps (−200). Agent 2 starts only 5 steps from `(5,5)` while Agent 1 is 10 steps away. For an independent learner, rushing to `(5,5)` maximizes individual return by ending the episode quickly. Because both agents optimize independently, they converge to a **solo-rushing equilibrium**: 100% solo at 0, 77.8% solo at −1.

### 5.2 Goal-Avoidance Timeout Trap (Harsh Penalties: −10 to −20)
When `solo_penalty` is `-10` or `-20`, approaching `(5,5)` alone triggers a heavy penalty. Because Agent 2 reaches the goal area much earlier than Agent 1, it repeatedly experiences negative outcomes near the goal. Under independent Q-learning with shared rewards and ε-greedy exploration, Q-values for entering the goal become poisoned. Both agents learn that **avoiding the goal** is safer than risking a solo penalty, stalling until the 200-step timeout: 83.4% timeouts at −20, 63.7% at −10.

### 5.3 Boundary Instability and Bimodality at −10
At `solo_penalty = -10`, the standard deviation is large (0.259). Per-seed inspection confirms **bimodality**:
- **8/10 seeds** fall fully into the timeout trap (success 0.00, 68–78 timeouts, 22–32 solos).
- **Seed 1** partially escapes: 0.86 success, 0 timeouts.
- **Seed 9** partially escapes: 0.22 success, 58 timeouts.

The mean of 0.108 with std 0.259 reflects this bimodality: −10 sits on the unstable cliff between the coordination window and the timeout trap, making convergence highly sensitive to random initialization and exploration trajectories.

### 5.4 Why Centralized Joint-Action Learning Escapes
A single learner over the 25 joint actions observes the joint outcome of both agents. It can directly represent the value of joint actions like "Agent 2 stays at `(5,4)` while Agent 1 approaches." It does not suffer from independent agents assigning conflicting values to the same shared reward. Consequently, it discovers the wait-then-enter policy across penalty magnitudes (93.8% at −2; 97.7% at −10).

---

## 6. Limitations & Scope

1. **Full Joint Observation:** Both agents observe `[r1, c1, r2, c2]`. Therefore, this is not a Dec-POMDP, and Group C is a *centralized joint-action controller*, not a CTDE (centralized training with decentralized execution) method. A centralized critic would have no extra information to exploit here.
2. **Tabular Q-Learning & Scale:** Only tabular Q-learning on a 6×6 grid (1,296 joint states × 5 actions per agent) is tested. Results may differ with function approximation (DQN/PPO), larger grids, or continuous states.
3. **Boundary Estimation:** 10 seeds suffice to show bimodality at −10, but more seeds would sharpen the phase-boundary estimate.
4. **No Explicit Communication:** Agents cannot signal; coordination must emerge purely through state observation and reward shaping.

---

## 7. Reproducibility & Repository Structure

All experiments run on CPU (Google Colab free tier) in a few minutes per group.

```text
marl_project/
├── env.py              # CoopGridWorld (6×6, solo_penalty, success/solo/timeout)
├── agents.py           # IQLAgent, CentralizedQAgent, state_to_idx
├── train.py            # run_group(group, seed, solo_penalty=...)
├── sweep.py            # 6-penalty × 10-seed sweep with resume support
├── plot.py             # Generates results.png and outcomes.png
├── plot_sweep.py       # Generates sweep.png
├── report.md           # This report
├── README.md           # Quick-start and summary
└── requirements.txt    # numpy, matplotlib, pandas