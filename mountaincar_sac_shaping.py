"""Try mechanical-energy shaping for SAC with native MountainCar evaluation."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from agents import SAC
from environments import Collectors, TASKS, evaluate
from evaluate import load_actor
from select_models import write_csv

ENVIRONMENT = 'MountainCar-v0'
GAMMA = 0.99
RATE = 0.001
TEMPERATURES = (0.001, 0.002)
ENERGY_SCALES = (80.0, 160.0)
BUDGET = 40_960
INTERVAL = 1_024
VALIDATION_SEED = 6_008_042
TEST_SEED = 7_008_042


def potential(transformed, scale):
    position = 0.9 * transformed[:, 0] - 0.3
    # Relative height plus kinetic energy, scaled by the simulator's max speed.
    height = 0.0025 / 3 * (1 + torch.sin(3 * position))
    kinetic = 0.5 * (0.07 * transformed[:, 1]).square()
    return scale * (height + kinetic) / (0.5 * 0.07 ** 2)


@torch.inference_mode()
def counts(actor, seed, episodes):
    # Step real Gymnasium environments, with one batched policy call each round.
    envs = [gym.make(ENVIRONMENT) for _ in range(episodes)]
    rngs = [torch.Generator().manual_seed(seed + i) for i in range(episodes)]
    try:
        states = [env.reset(seed=seed+i)[0] for i, env in enumerate(envs)]
        active = list(range(episodes))
        successes = 0
        while active:
            obs = torch.from_numpy(np.asarray([states[i] for i in active]))
            inputs = torch.stack(((obs[:, 0]+0.3)/0.9, obs[:, 1]/0.07), dim=1)
            probs = actor(inputs).softmax(-1)
            remaining = []
            for index, prob in zip(active, probs):
                action = torch.multinomial(prob, 1, generator=rngs[index]).item()
                states[index], _, terminated, truncated, _ = envs[index].step(action)
                successes += int(terminated)
                if not (terminated or truncated):
                    remaining.append(index)
            active = remaining
        return successes
    finally:
        for env in envs:
            env.close()


def train(job):
    root, temp, scale = job
    path = root / f'alpha{temp:g}-energy{scale:g}'
    path.mkdir(parents=True, exist_ok=True)
    output = path / 'validation.json'
    if output.exists():
        return json.loads(output.read_text())
    torch.set_num_threads(1)
    repeat, _, seed, _ = TASKS[ENVIRONMENT]
    assert repeat == 1
    torch.manual_seed(seed)
    envs = Collectors(ENVIRONMENT, seed)
    agent = SAC(2, 3, RATE, GAMMA, alpha=temp)
    rows = []
    try:
        for steps in range(8, BUDGET + 1, 8):
            state, action, reward, successor, terminal, boundary = envs.step(agent.act(envs.states))
            shaped = reward + GAMMA * (~terminal) * potential(successor, scale) - potential(state, scale)
            agent.observe((state, action, shaped, successor, terminal, boundary))
            if steps % INTERVAL:
                continue
            result = dict(temperature=temp, scale=scale, steps=steps)
            if steps < 4_096:
                continue
            first = counts(agent.actor, VALIDATION_SEED + 10_000, 48)
            total = first + counts(agent.actor, VALIDATION_SEED + 10_048, 252) if first <= 9 else None
            result['successes'] = total
            rows.append(result)
            if total is not None and 2 <= total <= 12:
                folder = path / str(steps)
                folder.mkdir(exist_ok=True)
                torch.save(agent.actor.state_dict(), folder / 'actor.pt')
                (folder / 'history.json').write_text(json.dumps(dict(config=dict(dims=[2, 3]), **result)))
                result['folder'] = str(folder.relative_to(root))
                if 4 <= total <= 8:
                    break
    finally:
        envs.close()
    output.write_text(json.dumps(rows, indent=2))
    return rows


def run(root, workers):
    jobs = [(root, temperature, scale) for temperature, scale in product(TEMPERATURES, ENERGY_SCALES)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(train, jobs))
    rows = [row for trial in results for row in trial]
    (root / 'validation.json').write_text(json.dumps(rows, indent=2))
    # Target 2% during validation on 300 starts. Freeze one checkpoint for the fresh test.
    candidates = [row for row in rows if row.get('folder')]
    if not candidates:
        print('No checkpoint produced 2–12 successes on 300 validation starts.')
        return
    selected = min(candidates, key=lambda row: (abs(row['successes']-6), row['steps']))
    mode = 'sampled'
    selection = dict(action_rule=mode, **selected)
    (root / 'selection.json').write_text(json.dumps(selection, indent=2))
    torch.set_num_threads(1)
    actor, _ = load_actor(root / selected['folder'])
    tests = evaluate(actor, ENVIRONMENT, TEST_SEED, 100, sample_actions=mode == 'sampled')
    write_csv(root / 'episodes.csv', tests)
    print(selection, 'test successes', sum(r['success'] for r in tests), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('.work/mountaincar-sac-confirmation'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run(args.out, args.workers)
