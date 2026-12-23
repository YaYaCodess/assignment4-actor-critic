"""Explain ties by replaying MountainCar tests. Never used in training or selection."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import gymnasium as gym
import torch

from environments import TASKS, features
from evaluate import load_actor
from select_models import write_csv


@torch.inference_mode()
def replay(actor, env, test):
    seed = int(test['seed'])
    obs, _ = env.reset(seed=seed)
    peak = float(obs[0])
    previous = None
    changes = steps = 0
    while True:
        action = actor(torch.from_numpy(features('MountainCar-v0', obs))).argmax().item()
        changes += int(previous is not None and action != previous)
        previous = action
        obs, _, term, trunc, _ = env.step(action)
        steps += 1
        peak = max(peak, float(obs[0]))
        if term or trunc:
            break
    assert steps == int(test['steps']) and -steps == float(test['reward'])
    assert bool(term) == (test['success'] == 'True')
    return dict(method=test['method'], replicate=test['replicate'], seed=seed,
                peak_position=peak, action_changes=changes, success=bool(term))


def run(root):
    task = 'MountainCar-v0'
    assert TASKS[task][0] == 1
    torch.set_num_threads(1)
    selected = json.loads((root / 'selection.json').read_text())
    with (root / 'episodes.csv').open(newline='') as stream:
        tests = [r for r in csv.DictReader(stream) if r['env'] == task]
    data = []
    with gym.make(task) as env:
        for choice in selected:
            if choice['env'] != task or not choice['selected']:
                continue
            for i, folder in enumerate(choice['folders']):
                actor, history = load_actor(root / folder)
                assert history['config']['repeat'] == 1
                rows = [replay(actor, env, r) for r in tests
                        if r['method'] == choice['method'] and int(r['replicate']) == i]
                print(choice['method'], i, 'mean peak', mean(r['peak_position'] for r in rows),
                      'best', max(r['peak_position'] for r in rows),
                      'mean switches', mean(r['action_changes'] for r in rows))
                data.extend(rows)
    assert len(data) == len(tests)
    write_csv(root / 'mountaincar_paths.csv', data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results'))
    run(parser.parse_args().out)
