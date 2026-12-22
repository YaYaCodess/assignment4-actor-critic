"""Replay the selected primary configurations sequentially at equal decision budgets."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from select_models import write_csv
from train import fit


def benchmark(root):
    selected = json.loads((root / 'selection.json').read_text())
    smoke = json.loads((root / 'plan.json').read_text())['smoke']
    stats = []
    with TemporaryDirectory() as temp:
        for row in selected:
            if not row['selected']:
                continue
            env, method = row['env'], row['method']
            folder = Path(temp) / env / method
            data = fit(folder, env, method, row['gamma'], row['lr'], smoke)
            checkpoint, last = data['best'], data['history'][-1]
            expected = torch.load(root / row['folder'] / 'actor.pt', weights_only=True)
            actual = torch.load(folder / 'actor.pt', weights_only=True)
            same = all(torch.equal(actual[k], expected[k]) for k in expected)
            duration = next(x['seconds'] for x in data['history'] if x['decisions'] == row['decisions'])
            stats.append(dict(env=env, method=method, full_decisions=last['decisions'],
                              full_steps=last['steps'], full_seconds=last['seconds'],
                              selected_decisions=row['decisions'], selected_seconds=duration,
                              same_weights=same, validation=checkpoint['validation']))
            print(stats[-1], flush=True)
    write_csv(root / 'benchmark.csv', stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results'))
    benchmark(parser.parse_args().out)
