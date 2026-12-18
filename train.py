import numpy as np
import json, os
from env import CoopGridWorld
from agents import IQLAgent, CentralizedQAgent, state_to_idx

def run_group(group, seed, episodes=2000, size=6, max_steps=200,
              solo_penalty=None, save_dir=None):
    np.random.seed(seed)
    if solo_penalty is None:
        solo_penalty = -1.0 if group == "B" else -10.0
    env = CoopGridWorld(size=size, max_steps=max_steps, solo_penalty=solo_penalty)
    n_states = size ** 4

    if group in ("A", "B"):
        agents, centralized = [IQLAgent(n_states) for _ in range(2)], None
    elif group == "C":
        agents, centralized = None, CentralizedQAgent(n_states)
    else:
        raise ValueError(group)

    returns, successes, outcomes, lengths = [], [], [], []
    for ep in range(episodes):
        obs = env.reset()
        states = [state_to_idx(o, size) for o in obs]
        ep_return = 0.0
        done = False
        while not done:
            if centralized is not None:
                joint_a = centralized.act(states[0], ep)
                actions = [joint_a // 5, joint_a % 5]
            else:
                actions = [agents[i].act(states[i], ep) for i in range(2)]
            next_obs, rewards, done, _ = env.step(actions)
            next_states = [state_to_idx(o, size) for o in next_obs]
            if centralized is not None:
                centralized.update(states[0], joint_a, rewards[0], next_states[0], done)
            else:
                for i in range(2):
                    agents[i].update(states[i], actions[i], rewards[i], next_states[i], done)
            states = next_states
            ep_return += rewards[0]
        returns.append(ep_return)
        lengths.append(env.steps)
        if env.is_success():
            outcomes.append("success"); successes.append(1)
        elif any(p == env.goal for p in env.positions):
            outcomes.append("solo"); successes.append(0)
        else:
            outcomes.append("timeout"); successes.append(0)

    result = {"group": group, "seed": seed, "solo_penalty": solo_penalty,
              "returns": returns, "successes": successes,
              "outcomes": outcomes, "lengths": lengths}
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        tag = f"pen{abs(int(solo_penalty))}" if solo_penalty not in (-10.0, -1.0) else ""
        fname = f"{group}{tag}_seed{seed}.json"
        with open(os.path.join(save_dir, fname), "w") as f:
            json.dump(result, f)
    return result

if __name__ == "__main__":
    import sys
    group = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
    for seed in seeds:
        r = run_group(group, seed, save_dir="/content/drive/MyDrive/marl_results")
        last = r["outcomes"][-100:]
        print(f"[{group}] Seed {seed}: success={np.mean(r['successes'][-100:]):.3f}, "
              f"return={np.mean(r['returns'][-100:]):.2f}, "
              f"timeout={last.count('timeout')}/100, solo={last.count('solo')}/100")
