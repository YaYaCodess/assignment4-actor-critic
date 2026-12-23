"""One decision may span several native steps. Always report native totals."""
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch

# action repeat, training decisions, training seed, first held-out seed
TASKS = {
    'CartPole-v1': (1, 32768, 42, 4000042),
    'Acrobot-v1': (4, 16384, 7042, 4007042),
    'MountainCar-v0': (1, 163840, 8042, 8008042),
}


def features(name, x):
    if name == 'CartPole-v1':
        return x / np.array([2.4, 3., 0.21, 3.5], np.float32)
    if name == 'MountainCar-v0':
        return np.array([(x[0] + 0.3) / 0.9, x[1] / 0.07], np.float32)
    return x / np.array([1, 1, 1, 1, 5, 10], np.float32)


def advance(env, action, repeat):
    total = 0.0
    for count in range(1, repeat + 1):
        obs, reward, terminated, truncated, _ = env.step(int(action))
        total += float(reward)
        if terminated or truncated:
            break
    return obs, total, count, bool(terminated), bool(truncated)


def success(name, terminated, truncated):
    if name == 'CartPole-v1':
        return truncated and not terminated
    return terminated


class Collectors:
    """Synchronous environments with explicit pre-reset successor observations."""

    def __init__(self, name, seed, count=8):
        self.name = name
        self.repeat = TASKS[name][0]
        self.envs = [gym.make(name) for _ in range(count)]
        self.actions = self.envs[0].action_space.n
        self.states = torch.from_numpy(np.stack([
            features(name, e.reset(seed=seed+i)[0]) for i, e in enumerate(self.envs)
        ]))
        self.steps = 0
        self.returns = [0.] * count
        self.lengths = [0] * count
        self.episodes = []

    def step(self, actions):
        next_obs, rewards, terminal, boundary = [], [], [], []
        for i, (env, action) in enumerate(zip(self.envs, actions.tolist())):
            x, r, length, term, trunc = advance(env, action, self.repeat)
            self.steps += length
            self.lengths[i] += length
            self.returns[i] += r
            next_obs.append(features(self.name, x))
            rewards.append(r / self.repeat)
            terminal.append(term)
            boundary.append(term or trunc)
            if term or trunc:
                self.episodes.append((self.returns[i], self.lengths[i]))
                self.returns[i], self.lengths[i] = 0., 0
        successors = torch.from_numpy(np.stack(next_obs))
        transition = (self.states, actions, torch.tensor(rewards), successors,
                      torch.tensor(terminal), torch.tensor(boundary))
        self.states = successors.clone()
        for i, done in enumerate(boundary):
            if done:
                x, _ = self.envs[i].reset()
                self.states[i] = torch.from_numpy(features(self.name, x))
        return transition

    def close(self):
        for e in self.envs:
            e.close()


@torch.inference_mode()
def evaluate(actor, name, first_seed, n, video=None, *, sample_actions=False):
    env = gym.make(name, render_mode='rgb_array' if video else None)
    if video:
        env = gym.wrappers.RecordVideo(env, video_folder=str(video), episode_trigger=lambda i: i == 0,
                                       name_prefix=name, disable_logger=True)
    rows = []
    try:
        for i in range(n):
            seed = first_seed + i
            x, _ = env.reset(seed=seed)
            if sample_actions:
                action_rng = torch.Generator().manual_seed(seed)
            score = steps = 0
            start = perf_counter()
            while True:
                logits = actor(torch.from_numpy(features(name, x)))
                if sample_actions:
                    a = torch.multinomial(logits.softmax(-1), 1, generator=action_rng).item()
                else:
                    a = logits.argmax().item()
                x, reward, count, term, trunc = advance(env, a, TASKS[name][0])
                steps += count
                score += reward
                if term or trunc:
                    break
            elapsed = perf_counter() - start
            rows.append(dict(episode=i+1, seed=seed, reward=score, steps=steps,
                             duration_ms=1000 * elapsed, terminated=term, truncated=trunc,
                             success=success(name, term, trunc)))
    finally:
        env.close()
    return rows
