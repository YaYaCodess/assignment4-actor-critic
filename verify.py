"""Check the complete experiment and optionally replay every held-out episode."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev

import torch
from moviepy import VideoFileClip

from environments import TASKS, evaluate, success
from evaluate import load_actor
from train import METHODS, GAMMAS, RATES


def rows(root, name):
    with (root / f'{name}.csv').open(newline='') as f:
        return list(csv.DictReader(f))


def verify(root, replay):
    torch.set_num_threads(1)
    grid = rows(root, 'sweep')
    summary = rows(root, 'summary')
    episodes = rows(root, 'episodes')
    demos = rows(root, 'demos')
    choices = json.loads((root / 'selection.json').read_text())
    assert len(grid) == 108 and len(choices) == 18
    assert len(summary) == 27 and len(episodes) == 2700 and len(demos) == 9
    panels = json.loads((root / 'charts/wandb-panels.json').read_text())
    assert len(panels) == 15
    for env in TASKS:
        _, _, base, test = TASKS[env]
        for method in METHODS:
            def group(data):
                return [r for r in data if r['env'] == env and r['method'] == method]

            assert {(float(r['gamma']), float(r['lr'])) for r in group(grid)} == {
                (g, lr) for g in GAMMAS for lr in RATES}
            chosen, = [x for x in group(choices) if x['selected']]
            assert chosen['mean_validation'] == max(mean(x['scores']) for x in group(choices))
            for i, folder in enumerate(chosen['folders']):
                actor, data = load_actor(root / folder)
                assert data['best']['decisions'] == chosen['decisions']
                assert data['config']['seed'] == base + 20000*i
                stats, = [r for r in group(summary) if int(r['replicate']) == i]
                tests = [r for r in group(episodes) if int(r['replicate']) == i]
                assert [int(r['seed']) for r in tests] == list(range(test, test+100))
                assert int(stats['successes']) == sum(r['success'] == 'True' for r in tests)
                for field in ('steps', 'duration_ms', 'reward'):
                    xs = [float(r[field]) for r in tests]
                    assert abs(mean(xs) - float(stats['mean_'+field])) < 1e-8
                    assert abs(pstdev(xs) - float(stats['sd_'+field])) < 1e-8
                for r in tests:
                    assert r['success'] == str(success(env, r['terminated']=='True', r['truncated']=='True'))
                    assert float(r['duration_ms']) > 0
                if replay:
                    for original, new in zip(tests, evaluate(actor, env, test, 100), strict=True):
                        for key in ('reward', 'steps', 'terminated', 'truncated', 'success'):
                            assert original[key] == str(new[key]), (env, method, i, original['seed'], key)
            demo, = group(demos)
            assert int(demo['seed']) == test+10000
            with VideoFileClip(str(root / 'videos' / f'{env}-{method}.mp4'), audio=False) as clip:
                assert abs(clip.duration * clip.fps - int(demo['steps']) - 1) < 1
                assert clip.get_frame(clip.duration / 2).std() > 1
            print(env, method, 'OK', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    verify(args.out, args.replay)
