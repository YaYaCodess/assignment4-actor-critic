"""Small, deterministic checks for the algorithms and the experiment protocol."""
import unittest
import math

import torch
import gymnasium as gym

from agents import ActorCritic, Replay, SAC, advantages, clipped_loss, soft_value
from environments import Collectors, TASKS, advance, success


class LearningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        torch.set_num_threads(1)

    def test_timeout_bootstraps_but_cuts_trace(self):
        reward = torch.tensor([[1.], [2.], [100.]])
        terminal = torch.tensor([[False], [False], [True]])
        boundary = torch.tensor([[False], [True], [True]])
        out = advantages(reward, torch.zeros_like(reward), torch.full_like(reward, 4.),
                         terminal, boundary, 0.5, 1.)
        torch.testing.assert_close(out, torch.tensor([[5.], [4.], [100.]]))

    def test_ppo_clips_in_correct_direction(self):
        # Large positive gains and very low ratios on bad actions are capped.
        ratios = torch.tensor([1.5, .5, 1.5, .5])
        adv = torch.tensor([1., -1., -1., 1.])
        loss = clipped_loss(ratios.log(), torch.zeros(4), adv)
        self.assertAlmostEqual(loss.item(), -(1.2 - .8 - 1.5 + .5) / 4)

    def test_sac_exact_expectation(self):
        q = torch.tensor([[2., 4.]])
        logp = torch.tensor([[.5, .5]]).log()
        self.assertAlmostEqual(soft_value(logp, q, .2).item(), 3 + .2 * math.log(2), places=6)

    def test_replay_wrap(self):
        replay = Replay(4)
        replay.add((torch.arange(3),))
        replay.add((torch.arange(3, 6),))
        self.assertEqual(sorted(replay.data[0].tolist()), [2, 3, 4, 5])

    def test_real_updates(self):
        for method in ('PPO', 'A2C', 'SAC'):
            with self.subTest(method=method):
                agent = (SAC(4, 2, .001, .9) if method == 'SAC' else
                         ActorCritic(method, 4, 2, .001, .9))
                init = agent.actor[-1].weight.detach().clone()
                batch = Collectors('CartPole-v1', 5)
                try:
                    for _ in range(32):
                        agent.observe(batch.step(agent.act(batch.states)))
                    self.assertFalse(torch.equal(init, agent.actor[-1].weight))
                    self.assertTrue(torch.isfinite(agent.actor(batch.states)).all())
                    if method == 'SAC':
                        self.assertFalse(any(p.requires_grad for p in agent.targets.parameters()))
                        self.assertFalse(torch.equal(agent.critics[0][-1].weight, agent.targets[0][-1].weight))
                finally:
                    batch.close()


class ProtocolTests(unittest.TestCase):
    def test_mountaincar_uses_one_native_step_per_decision(self):
        batch = Collectors('MountainCar-v0', 8042, count=1)
        try:
            for i, action in enumerate([0, 2, 1, 0], start=1):
                _, _, reward, _, _, _ = batch.step(torch.tensor([action]))
                self.assertEqual(batch.steps, i)
                self.assertEqual(reward.item(), -1.)
        finally:
            batch.close()

    def test_repeat_stops_at_limit(self):
        env = gym.make('MountainCar-v0', max_episode_steps=3)
        try:
            env.reset(seed=42)
            _, reward, n, term, trunc = advance(env, 1, 20)
            self.assertEqual((reward, n, term, trunc), (-3., 3, False, True))
            self.assertFalse(success('MountainCar-v0', term, trunc))
        finally:
            env.close()

    def test_success_at_limit(self):
        self.assertTrue(success('CartPole-v1', False, True))
        self.assertFalse(success('CartPole-v1', True, True))
        self.assertTrue(success('Acrobot-v1', True, True))
        self.assertFalse(success('Acrobot-v1', False, True))

    def test_separate_seeds(self):
        for _, _, base, test in TASKS.values():
            seeds = [set(range(base+i, base+i+8)) for i in (0, 20000, 40000)]
            seeds += [set(range(base+100000, base+100010)), set(range(test, test+100)), {test+10000}]
            self.assertEqual(sum(map(len, seeds)), len(set.union(*seeds)))


if __name__ == '__main__':
    unittest.main()
