"""Lock hyperparameters and checkpoints using validation only."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from train import fit


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def screen(root):
    plan = json.loads((root / 'plan.json').read_text())
    trials = []
    finalists = []
    for env in plan['environments']:
        for method in plan['methods']:
            group = []
            for gamma, lr in plan['grid']:
                folder = Path('trials') / env / method / f'g{gamma}-lr{lr:g}'
                data = json.loads((root / folder / 'history.json').read_text())
                best, last = data['best'], data['history'][-1]
                group.append(dict(env=env, method=method, gamma=gamma, lr=lr,
                                  validation=best['validation'], decisions=best['decisions'],
                                  steps=best['steps'], seconds=best['seconds'],
                                  avg_validation=mean(x['validation'] for x in data['history']),
                                  full_steps=last['steps'], full_seconds=last['seconds'],
                                  folder=str(folder)))
            # Ties prefer consistently high validation, then earlier convergence, then grid order.
            group.sort(key=lambda x: (-x['validation'], -x['avg_validation'], x['decisions']))
            trials.extend(group)
            finalists.extend(group[:2])
    write_csv(root / 'sweep.csv', trials)
    return finalists, plan['smoke']


def refit(job):
    root, row, offset = job
    folder = Path('refits') / Path(row['folder']).relative_to('trials') / f"n{row['decisions']}-offset{offset}"
    data = fit(root / folder, row['env'], row['method'], row['gamma'], row['lr'],
               False, seed_offset=offset, fixed_end=row['decisions'])
    return str(folder), data['best']['validation']


def choose(root, workers):
    finalists, smoke = screen(root)
    offsets = [] if smoke else [20000, 40000]
    jobs = [(root, row, offset) for row in finalists for offset in offsets]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        refits = list(pool.map(refit, jobs))
    winners = {}
    for row in finalists:
        paths = [row['folder']]
        scores = [row['validation']]
        for _ in offsets:
            folder, score = refits.pop(0)
            paths.append(folder)
            scores.append(score)
        row.update(folders=paths, scores=scores, mean_validation=mean(scores))
        pair = (row['env'], row['method'])
        if pair not in winners or row['mean_validation'] > winners[pair]['mean_validation']:
            winners[pair] = row
    for row in finalists:
        row['selected'] = row is winners[(row['env'], row['method'])]
    (root / 'selection.json').write_text(json.dumps(finalists, indent=2))
    for row in winners.values():
        print(row['env'], row['method'], row['gamma'], row['lr'], row['decisions'], row['scores'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    choose(args.out, args.workers)
