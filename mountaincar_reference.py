"""Compare one-step MountainCar policies at the previous DDQN baseline budget."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter

import gymnasium as gym
import torch

from agents import ActorCritic, SAC
from environments import TASKS, evaluate, features
from evaluate import load_actor
from select_models import write_csv
from train import GAMMAS, METHODS, RATES, fit

ENVIRONMENT = 'MountainCar-v0'
BUDGET = 20_000
TRAINING_EPISODES = 100
DDQN_DISCOUNT = 0.99
DDQN_LEARNING_RATE = 0.001
SAC_TEMPERATURES = (0.05, 0.01, 0.005, 0.001)


def train_reference_trial(job):
    root, method, gamma, learning_rate = job
    folder = Path('trials') / method / f'g{gamma}-lr{learning_rate:g}'
    history = fit(root / folder, ENVIRONMENT, method, gamma, learning_rate,
                  False, decision_budget=BUDGET, select_final=True)
    checkpoint = history['best']
    assert checkpoint == history['history'][-1]
    assert checkpoint['steps'] == checkpoint['decisions'] == BUDGET
    return dict(method=method, gamma=gamma, learning_rate=learning_rate,
                validation_return=checkpoint['validation'], training_steps=checkpoint['steps'],
                training_episodes=checkpoint['episodes'], training_seconds=checkpoint['seconds'],
                folder=str(folder))


def train_ddqn_budget_trial(job, sac_temperature=None):
    """Use Assignment 3's single environment and seeded episode resets."""
    root, method, seed = job
    folder = Path('trials') / method
    if sac_temperature is not None:
        folder /= f'alpha{sac_temperature:g}'
    path = root / folder
    path.mkdir(parents=True, exist_ok=True)
    record = path / 'history.json'
    if record.is_file() and (path / 'actor.pt').is_file():
        summary = json.loads(record.read_text())['summary']
        summary.setdefault('temperature', 0.05 if method == 'SAC' else None)
        return summary

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rewards = []
    seconds = 0.0
    with gym.make(ENVIRONMENT) as env:
        dims = (env.observation_space.shape[0], int(env.action_space.n))
        args = (*dims, DDQN_LEARNING_RATE, DDQN_DISCOUNT)
        if method == 'SAC':
            agent = SAC(*args) if sac_temperature is None else SAC(*args, alpha=sac_temperature)
        else:
            agent = ActorCritic(method, *args)
        for episode in range(TRAINING_EPISODES):
            start = perf_counter()
            state, _ = env.reset(seed=seed + episode)
            state = torch.from_numpy(features(ENVIRONMENT, state)).unsqueeze(0)
            episode_return = steps = 0
            while True:
                action = agent.act(state)
                observation, reward, terminated, truncated, _ = env.step(action.item())
                boundary = terminated or truncated
                successor = torch.from_numpy(features(ENVIRONMENT, observation)).unsqueeze(0)
                transition = (state, action, torch.tensor([reward]), successor,
                              torch.tensor([terminated]), torch.tensor([boundary]))
                agent.observe(transition, flush=boundary and episode == TRAINING_EPISODES - 1)
                state = successor
                episode_return += reward
                steps += 1
                if boundary:
                    break
            seconds += perf_counter() - start
            rewards.append((episode_return, steps))

    base_seed = TASKS[ENVIRONMENT][2]
    validation = evaluate(agent.actor, ENVIRONMENT, base_seed + 1_000_000, 10)
    summary = dict(method=method, gamma=DDQN_DISCOUNT, learning_rate=DDQN_LEARNING_RATE,
                   validation_return=mean(row['reward'] for row in validation),
                   training_steps=sum(steps for _, steps in rewards),
                   training_episodes=len(rewards), training_seconds=seconds, folder=str(folder),
                   temperature=agent.alpha if method == 'SAC' else None)
    torch.save(agent.actor.state_dict(), path / 'actor.pt')
    data = dict(config=dict(dims=dims, repeat=1, seed=seed, collectors=1),
                summary=summary, training=rewards, validation=validation)
    temp = record.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(record)
    print(summary, flush=True)
    return summary


def train_sac_trial(job):
    root, seed, temperature = job
    return train_ddqn_budget_trial((root, 'SAC', seed), sac_temperature=temperature)


def tune_sac(root, workers):
    repeat, _, seed, test_seed = TASKS[ENVIRONMENT]
    if repeat != 1:
        raise ValueError('MountainCar requires exactly one simulator step per decision.')
    root = root / 'ddqn-100-episodes-sac-temperature'
    with ProcessPoolExecutor(max_workers=workers) as pool:
        trials = list(pool.map(train_sac_trial, [(root, seed, alpha) for alpha in SAC_TEMPERATURES]))
    selected = max(trials, key=lambda row: row['validation_return'])
    write_csv(root / 'trials.csv', trials)
    write_csv(root / 'selected.csv', [selected])
    test_selected(root, [selected], test_seed)


def test_selected(root, selected, test_seed):
    torch.set_num_threads(1)
    summary, episodes = [], []
    for trial in selected:
        actor, _ = load_actor(root / trial['folder'])
        for mode in ('greedy', 'sampled'):
            tests = evaluate(actor, ENVIRONMENT, test_seed, 100, sample_actions=mode == 'sampled')
            episodes.extend(dict(method=trial['method'], action_rule=mode, **row) for row in tests)
            result = dict(method=trial['method'], action_rule=mode, tests=len(tests),
                          successes=sum(row['success'] for row in tests),
                          mean_return=mean(row['reward'] for row in tests),
                          mean_steps=mean(row['steps'] for row in tests))
            summary.append(result)
            print(result, flush=True)
    write_csv(root / 'episodes.csv', episodes)
    write_csv(root / 'summary.csv', summary)


def run(root, workers, matched_episodes, train_seed):
    repeat, _, base_seed, test_seed = TASKS[ENVIRONMENT]
    if repeat != 1:
        raise ValueError('MountainCar requires exactly one simulator step per decision.')
    protocol = 'ddqn-100-episodes' if matched_episodes else 'ddqn-20000-steps'
    if train_seed != base_seed:
        protocol += f'-seed{train_seed}'
    root = root / protocol
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if matched_episodes:
            trials = list(pool.map(train_ddqn_budget_trial,
                                   [(root, method, train_seed) for method in METHODS]))
        else:
            jobs = [(root, method, gamma, learning_rate)
                    for method, gamma, learning_rate in product(METHODS, GAMMAS, RATES)]
            trials = list(pool.map(train_reference_trial, jobs))

    # Choose final checkpoints using validation return and keep grid order on ties.
    selected = [max((row for row in trials if row['method'] == method),
                    key=lambda row: row['validation_return']) for method in METHODS]
    write_csv(root / 'trials.csv', trials)
    write_csv(root / 'selected.csv', selected)
    test_selected(root, selected, test_seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('.work/mountaincar-reference'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--match-ddqn-episodes', action='store_true',
                        help='Use Assignment 3’s single environment, 100 episodes and common settings.')
    parser.add_argument('--train-seed', type=int,
                        help='Override the training seed only for the 100-episode protocol.')
    parser.add_argument('--tune-sac-temperature', action='store_true',
                        help='Sweep SAC’s entropy coefficient at the 100-episode budget.')
    args = parser.parse_args()
    if args.train_seed is not None and not args.match_ddqn_episodes:
        parser.error('--train-seed requires --match-ddqn-episodes')
    train_seed = TASKS[ENVIRONMENT][2] if args.train_seed is None else args.train_seed
    if args.tune_sac_temperature:
        if args.match_ddqn_episodes or args.train_seed is not None:
            parser.error('Use --tune-sac-temperature on its own to run the reference SAC sweep.')
        tune_sac(args.out, args.workers)
    else:
        run(args.out, args.workers, args.match_ddqn_episodes, train_seed)
