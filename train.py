"""Run the factorial search. No test episodes are used in this file."""
import argparse
import itertools
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch

from agents import ActorCritic, SAC
from environments import Collectors, TASKS, evaluate

METHODS = ['PPO', 'A2C', 'SAC']
GAMMAS = [0.5, 0.7, 0.9, 0.99]
RATES = [1e-3, 1e-4, 1e-5]


def fit(path, env, method, gamma, lr, smoke, seed_offset=0, fixed_end=None, *,
        decision_budget=None, select_final=False):
    """Screen quarterly or refit to an already selected decision count."""
    path.mkdir(parents=True, exist_ok=True)
    record = path / 'history.json'
    torch.set_num_threads(1)
    repeat, budget, seed, _ = TASKS[env]
    if smoke:
        budget = 512
    if decision_budget is not None:
        if decision_budget < 32 or decision_budget % 32:
            raise ValueError('Use a budget divisible by 32 for four checks with eight collectors.')
        budget = decision_budget
    validation_seed = seed + 100000
    seed += seed_offset
    torch.manual_seed(seed)
    if record.exists() and (path / 'actor.pt').exists():
        data = json.loads(record.read_text())
        cfg = data['config']
        if ((cfg['repeat'], cfg['budget'], cfg['seed']) != (repeat, budget, seed)
                or cfg.get('select_final', False) != select_final):
            raise ValueError(f'Incompatible cached run at {path}. Use a fresh --out directory.')
        return data
    batch = Collectors(env, seed)
    dims = (batch.states.shape[1], int(batch.actions))
    if method == 'SAC':
        agent = SAC(*dims, lr, gamma)
    else:
        agent = ActorCritic(method, *dims, lr, gamma)
    config = dict(env=env, method=method, gamma=gamma, lr=lr, seed=seed, repeat=repeat,
                  budget=budget, dims=dims, smoke=smoke)
    if select_final:
        config['select_final'] = True
    history = []
    best = None
    elapsed = decisions = 0
    try:
        for part in range(1, (1 if smoke else 4) + 1):
            end = budget if smoke else budget * part // 4
            start = perf_counter()
            while decisions < end:
                actions = agent.act(batch.states)
                decisions += len(actions)
                agent.observe(batch.step(actions), flush=(decisions == end))
            elapsed += perf_counter() - start
            if fixed_end is not None and end < fixed_end:
                continue
            val = evaluate(agent.actor, env, validation_seed, 2 if smoke else 10)
            scores = [x['reward'] for x in val]
            row = dict(decisions=decisions, steps=batch.steps, seconds=elapsed,
                       episodes=len(batch.episodes), validation=float(np.mean(scores)), scores=scores)
            history.append(row)
            if select_final or best is None or row['validation'] > best['validation']:
                best = row
                torch.save(agent.actor.state_dict(), path / 'actor.pt')
            if fixed_end is not None:
                break
    finally:
        batch.close()
    data = dict(config=config, history=history, best=best, training=batch.episodes,
                versions=dict(torch=str(torch.__version__), numpy=np.__version__, gym=gym.__version__,
                              platform=platform.system()+' '+platform.machine()))
    temp = record.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=1))
    temp.replace(record)
    return data


def train(job):
    root, env, method, gamma, lr, smoke = job
    path = root / 'trials' / env / method / f'g{gamma}-lr{lr:g}'
    data = fit(path, env, method, gamma, lr, smoke)
    best, elapsed = data['best'], data['history'][-1]['seconds']
    return f'{env} {method} gamma={gamma} lr={lr:g} validation={best["validation"]:.1f} train={elapsed:.1f}s'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    root = args.out or Path('smoke' if args.smoke else 'results')
    root.mkdir(parents=True, exist_ok=True)
    grid = [(0.9, 0.001)] if args.smoke else list(itertools.product(GAMMAS, RATES))
    jobs = [(root, env, method, g, lr, args.smoke) for g, lr in reversed(grid)
            for env in TASKS for method in METHODS]
    plan = dict(smoke=args.smoke, grid=grid, environments=list(TASKS), methods=METHODS)
    manifest = root / 'plan.json'
    if manifest.exists() and manifest.read_text() != json.dumps(plan, indent=2):
        raise ValueError('Incompatible experiment folder. Use --out for a fresh run.')
    manifest.write_text(json.dumps(plan, indent=2))
    print(f'{len(jobs)} trials, {args.workers} workers', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(train, jobs), 1):
            print(i, result, flush=True)


if __name__ == '__main__':
    main()
