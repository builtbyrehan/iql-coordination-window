import numpy as np

class IQLAgent:
    def __init__(self, n_states, n_actions=5, alpha=0.1, gamma=0.95,
                 eps_start=1.0, eps_end=0.05, eps_decay_episodes=1000):
        self.q = np.zeros((n_states, n_actions))
        self.alpha = alpha
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_episodes = eps_decay_episodes
        self.n_actions = n_actions

    def epsilon(self, episode):
        frac = min(1.0, episode / self.eps_decay_episodes)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, state, episode, greedy=False):
        if not greedy and np.random.rand() < self.epsilon(episode):
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.q[state]))

    def update(self, state, action, reward, next_state, done):
        target = reward + (0 if done else self.gamma * np.max(self.q[next_state]))
        self.q[state, action] += self.alpha * (target - self.q[state, action])


class LenientIQLAgent(IQLAgent):
    def update(self, state, action, reward, next_state, done):
        target = reward + (0 if done else self.gamma * np.max(self.q[next_state]))
        if target > self.q[state, action]:
            self.q[state, action] += self.alpha * (target - self.q[state, action])


class CentralizedQAgent:
    def __init__(self, n_states, n_actions_joint=25, alpha=0.1, gamma=0.95,
                 eps_start=1.0, eps_end=0.05, eps_decay_episodes=1000):
        self.q = np.zeros((n_states, n_actions_joint))
        self.alpha = alpha
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_episodes = eps_decay_episodes
        self.n_actions_joint = n_actions_joint

    def epsilon(self, episode):
        frac = min(1.0, episode / self.eps_decay_episodes)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, state, episode, greedy=False):
        if not greedy and np.random.rand() < self.epsilon(episode):
            return np.random.randint(self.n_actions_joint)
        return int(np.argmax(self.q[state]))

    def update(self, state, action, reward, next_state, done):
        target = reward + (0 if done else self.gamma * np.max(self.q[next_state]))
        self.q[state, action] += self.alpha * (target - self.q[state, action])


def state_to_idx(obs_array, size=6):
    r1, c1, r2, c2 = obs_array
    return ((r1 * size + c1) * size * size) + (r2 * size + c2)
