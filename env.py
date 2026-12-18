import numpy as np

class CoopGridWorld:
    def __init__(self, size=6, max_steps=200, solo_penalty=-10.0):
        self.size = size
        self.max_steps = max_steps
        self.solo_penalty = solo_penalty
        self.start_positions = [(0, 0), (size - 1, 0)]
        self.goal = (size - 1, size - 1)
        self.actions = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]  # U, D, L, R, Stay
        self.reset()

    def reset(self):
        self.positions = list(self.start_positions)
        self.steps = 0
        return self._get_obs()

    def _get_obs(self):
        return [np.array(self.positions[0] + self.positions[1]) for _ in range(2)]

    def _move(self, pos, action_idx):
        dr, dc = self.actions[action_idx]
        r, c = pos
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.size and 0 <= nc < self.size:
            return (nr, nc)
        return pos

    def step(self, actions):
        self.steps += 1
        for i, a in enumerate(actions):
            self.positions[i] = self._move(self.positions[i], a)

        at_goal = [p == self.goal for p in self.positions]
        if all(at_goal):
            reward, done = 10.0, True
        elif any(at_goal) and not all(at_goal):
            reward, done = self.solo_penalty, True
        elif self.steps >= self.max_steps:
            reward, done = -1.0, True
        else:
            reward, done = -1.0, False

        return self._get_obs(), [reward, reward], done, {}

    def is_success(self):
        return all(p == self.goal for p in self.positions)
