"""Evaluate locked actors on held-out starts and record independent demonstrations."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean, pstdev
from tempfile import TemporaryDirectory

import torch

from agents import network
from environments import TASKS, evaluate
from select_models import write_csv


def load_actor(folder):
    data = json.loads((folder / 'history.json').read_text())
    actor = network(*data['config']['dims'])
    actor.load_state_dict(torch.load(folder / 'actor.pt', map_location='cpu', weights_only=True))
    return actor.eval(), data


def record(actor, env, seed, video_dir, method, *, sample_actions=False):
    # Record RGB arrays headlessly, without launching a desktop window.
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    video_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=video_dir) as tmp:
        row = evaluate(actor, env, seed, 1, Path(tmp) / 'video',
                       sample_actions=sample_actions)[0]
        movie, = Path(tmp).glob('video/*.mp4')
        movie.replace(video_dir / f'{env}-{method}.mp4')
    del row['duration_ms']
    return dict(env=env, method=method, **row)


def run(root, videos=True):
    torch.set_num_threads(1)
    selected = json.loads((root / 'selection.json').read_text())
    smoke = json.loads((root / 'plan.json').read_text())['smoke']
    summary, episodes, demos = [], [], []
    for model in selected:
        if not model['selected']:
            continue
        env, method = model['env'], model['method']
        test_seed = TASKS[env][3]
        for index, path in enumerate(model['folders']):
            actor, data = load_actor(root / path)
            cfg, checkpoint = data['config'], data['best']
            assert checkpoint['decisions'] == model['decisions']
            assert (cfg['env'], cfg['method'], cfg['gamma'], cfg['lr']) == (
                env, method, model['gamma'], model['lr'])
            identity = dict(env=env, method=method, replicate=index, train_seed=cfg['seed'])
            rows = evaluate(actor, env, test_seed, 2 if smoke else 100)
            episodes.extend({**identity, **r} for r in rows)
            stats = dict(**identity, gamma=cfg['gamma'], lr=cfg['lr'], decisions=model['decisions'],
                         train_steps=checkpoint['steps'], train_seconds=checkpoint['seconds'],
                         validation=checkpoint['validation'], tests=len(rows),
                         successes=sum(r['success'] for r in rows))
            for key in ['reward', 'steps', 'duration_ms']:
                values = [r[key] for r in rows]
                stats['mean_'+key] = mean(values)
                stats['sd_'+key] = pstdev(values)
            summary.append(stats)
            print(env, method, index, stats['mean_reward'], stats['successes'], flush=True)
            if videos and index == 0:
                demos.append(record(actor, env, test_seed+10000, root / 'recordings', method))
    write_csv(root / 'episodes.csv', episodes)
    write_csv(root / 'summary.csv', summary)
    if videos:
        write_csv(root / 'demos.csv', demos)
        from video_results import build
        build(root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    run(args.out, not args.no_video)
