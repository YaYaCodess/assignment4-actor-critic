"""Categorical policies for discrete Gymnasium action spaces."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


def network(inputs, outputs, gain=1.0, activation=nn.Tanh):
    layers = nn.Sequential(nn.Linear(inputs, 64), activation(), nn.Linear(64, 64),
                           activation(), nn.Linear(64, outputs))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain if layer is layers[-1] else 2 ** 0.5)
            nn.init.zeros_(layer.bias)
    return layers


def optimize(loss, optimizer, model):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def select(values, actions):
    return values.gather(1, actions[:, None]).squeeze(1)


def advantages(reward, value, next_value, terminal, boundary, gamma, lam):
    """Time-major tensors. Bootstrap timeouts, never trace into the next reset."""
    delta = reward + gamma * (~terminal) * next_value - value
    adv = torch.empty_like(delta)
    tail = 0.0
    for t in reversed(range(len(delta))):
        tail = delta[t] + gamma * lam * (~boundary[t]) * tail
        adv[t] = tail
    return adv


def clipped_loss(log_prob, old_log_prob, advantage, epsilon=0.2):
    ratio = (log_prob - old_log_prob).exp()
    return -torch.minimum(ratio * advantage,
                          ratio.clamp(1 - epsilon, 1 + epsilon) * advantage).mean()


class ActorCritic:
    """A2C uses one synchronous update. PPO reuses a frozen batch for four epochs."""

    def __init__(self, method, obs, actions, lr, gamma):
        self.ppo = method == 'PPO'
        self.horizon = 32 if self.ppo else 5
        self.gamma = gamma
        self.actor = network(obs, actions, gain=0.01)
        self.critic = network(obs, 1)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.batch = []

    @torch.no_grad()
    def act(self, states):
        return torch.multinomial(self.actor(states).softmax(-1), 1).squeeze(1)

    def observe(self, transition, flush=False):
        self.batch.append(transition)
        if len(self.batch) < self.horizon and not flush:
            return
        # No weights have changed since the first action of this rollout.
        states, actions, rewards, successors, terminal, boundary = map(torch.stack, zip(*self.batch))
        self.batch.clear()
        with torch.no_grad():
            value = self.critic(states).squeeze(-1)
            next_value = self.critic(successors).squeeze(-1)
            adv = advantages(rewards, value, next_value, terminal, boundary,
                             self.gamma, 0.95 if self.ppo else 1.0)
            returns = (adv + value).flatten()
            adv = ((adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)).flatten()
            states, actions = states.flatten(0, 1), actions.flatten()
            old = select(self.actor(states).log_softmax(-1), actions)

        for _ in range(4 if self.ppo else 1):
            for idx in torch.randperm(len(states)).split(64 if self.ppo else len(states)):
                logp = self.actor(states[idx]).log_softmax(-1)
                chosen = select(logp, actions[idx])
                entropy = -(logp.exp() * logp).sum(-1).mean()
                if self.ppo:
                    policy_loss = clipped_loss(chosen, old[idx], adv[idx])
                else:
                    policy_loss = -(chosen * adv[idx]).mean()
                value_loss = 0.5 * F.mse_loss(self.critic(states[idx]).squeeze(-1), returns[idx])
                optimize(policy_loss - 0.01 * entropy, self.actor_opt, self.actor)
                optimize(value_loss, self.critic_opt, self.critic)


def soft_value(logp, q, alpha):
    """Exact categorical expectation of min(Q1,Q2) minus alpha times log pi."""
    return (logp.exp() * (q - alpha * logp)).sum(-1)


class Replay:
    def __init__(self, capacity=50000):
        self.capacity = capacity
        self.data = []
        self.cursor = self.size = 0

    def add(self, fields):
        n = len(fields[0])
        if not self.data:
            self.data = [x.new_empty((self.capacity, *x.shape[1:])) for x in fields]
        idx = (torch.arange(n) + self.cursor) % self.capacity
        for column, field in zip(self.data, fields):
            column[idx] = field
        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, n):
        idx = torch.randint(self.size, (n,))
        return tuple(column[idx] for column in self.data)


class SAC:
    """Discrete SAC with fixed entropy temperature and two slow target critics."""

    def __init__(self, obs, actions, lr, gamma, alpha=0.05):
        self.gamma, self.alpha = gamma, alpha
        self.actor = network(obs, actions, gain=0.01)
        self.critics = nn.ModuleList([network(obs, actions, activation=nn.ReLU) for _ in range(2)])
        self.targets = deepcopy(self.critics).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=lr)
        self.memory = Replay()

    @torch.no_grad()
    def act(self, states):
        logits = self.actor(states)
        if self.memory.size < 256:
            return torch.randint(logits.shape[1], (len(states),))
        return torch.multinomial(logits.softmax(-1), 1).squeeze(1)

    def observe(self, transition, flush=False):
        self.memory.add(transition[:5])
        if self.memory.size < 256:
            return
        s, a, r, next_s, terminal = self.memory.sample(128)
        with torch.no_grad():
            next_logp = self.actor(next_s).log_softmax(-1)
            min_q = torch.minimum(*(net(next_s) for net in self.targets))
            target = r + self.gamma * (~terminal) * soft_value(next_logp, min_q, self.alpha)
        loss = sum(F.mse_loss(select(net(s), a), target) for net in self.critics)
        optimize(loss, self.critic_opt, self.critics)

        with torch.no_grad():
            q = torch.minimum(*(net(s) for net in self.critics))
        actor_loss = -soft_value(self.actor(s).log_softmax(-1), q, self.alpha).mean()
        optimize(actor_loss, self.actor_opt, self.actor)
        with torch.no_grad():
            for slow, current in zip(self.targets.parameters(), self.critics.parameters()):
                slow.lerp_(current, 0.01)
