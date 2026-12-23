"""Build W&B charts from the saved experiment records, with portable PNG views."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path('.cache/matplotlib').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import wandb

from train import GAMMAS, METHODS, RATES, TASKS

COLORS = {'PPO': '#116999', 'A2C': '#b24f17', 'SAC': '#087866'}
INK = '#182e42'


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def series(data, title, xname):
    return wandb.plot.line_series(xs=[x for x, _ in data], ys=[y for _, y in data],
                                  keys=METHODS, title=title, xname=xname)


def traces(fig_dir, env, steps, duration):
    """Use separate panels so overlapping timeouts and perfect scores remain visible."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.5), sharex=True, sharey='row')
    fig.subplots_adjust(left=.08, right=.98, top=.80, bottom=.14, hspace=.32, wspace=.10)
    fig.text(.08, .93, f'{env}   /   held-out episodes', size=17, weight='bold', color=INK)
    direction = 'Longer is better' if env.startswith('Cart') else 'Shorter is better when the goal is reached'
    fig.text(.08, .877, f'{direction}.  Each column shows the same starts for one primary checkpoint.',
             size=10, color='#516378')
    for i, (chart, label) in enumerate(((steps, 'Native steps'), (duration, 'Elapsed ms'))):
        for j, key in enumerate(METHODS):
            ax = axes[i, j]
            x, y = np.array([(x, y) for x, name, y in chart.table.data if name == key]).T
            ax.plot(x, y, color=COLORS[key], lw=1.1, marker='.', ms=3.2)
            ax.axhline(y.mean(), color=INK, lw=1, ls='--', alpha=.75)
            ax.set_ylim(bottom=0)
            ax.set_xticks([1, 25, 50, 75, 100] if len(x) == 100 else [1, 2])
            ax.grid(axis='y', color='#dce6ed')
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9, colors=INK)
            if j == 0:
                ax.set_ylabel(label, color=INK)
            if i == 0:
                ax.set_title(key, loc='left', color=COLORS[key], weight='bold', size=11)
            ax.set_title(f'{y.mean():.2f} ± {y.std():.2f}', loc='right', color=INK, size=10)
    axes[0, 0].set_ylim(0, 210 if env.startswith('Mountain') else 525)
    fig.text(.08, .037, 'Test episode     /     Dashed lines mark means. Values show mean ± population SD.',
             color='#516378', size=10)
    fig.savefig(fig_dir / f'{env}.png', dpi=155)
    plt.close(fig)


def heatmap(fig_dir, sweep, selected):
    fig, axes = plt.subplots(3, 3, figsize=(10, 9))
    fig.subplots_adjust(top=.85, left=.16, right=.97, bottom=.08, hspace=.42, wspace=.26)
    fig.text(.04, .94, 'Validation return by discount and learning rate', size=17, weight='bold', color=INK)
    fig.text(.04, .90, 'Brighter cells score higher within each task. Orange borders mark the final three-seed selection.',
             size=10, color=INK)
    for i, env in enumerate(TASKS):
        task = [r for r in sweep if r['env'] == env]
        values = [float(r['validation']) for r in task]
        for j, method in enumerate(METHODS):
            ax = axes[i, j]
            mat = np.zeros((len(GAMMAS), len(RATES)))
            for row in task:
                if row['method'] == method:
                    mat[GAMMAS.index(float(row['gamma'])), RATES.index(float(row['lr']))] = float(row['validation'])
            im = ax.imshow(mat, vmin=min(values), vmax=max(values), cmap='viridis', aspect='auto')
            for (r, c), val in np.ndenumerate(mat):
                ax.text(c, r, f'{val:.1f}', color='white' if im.norm(val) < .52 else '#10212e',
                        ha='center', va='center', size=10)
            chosen = selected[env, method]
            ax.add_patch(Rectangle((RATES.index(chosen['lr'])-.47, GAMMAS.index(chosen['gamma'])-.46),
                                   .94, .92, fill=False, linewidth=2.5, edgecolor='#ff8133'))
            ax.set_xticks(range(3), ['1e-3', '1e-4', '1e-5'])
            ax.set_yticks(range(4), [str(g) for g in GAMMAS])
            ax.tick_params(length=0, colors=INK, labelsize=9)
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(method, color=COLORS[method], weight='bold')
            if j == 0:
                ax.set_ylabel(env + '    /    γ', weight='bold', color=INK)
    fig.text(.16, .024, 'Learning rate   /   Cells show the best quarterly mean over 10 validation starts in the initial sweep.',
             size=10, color=INK)
    fig.savefig(fig_dir / 'grid.png', dpi=155)
    plt.close(fig)


def build(root, mode):
    plan = json.loads((root / 'plan.json').read_text())
    selected = {(s['env'], s['method']): s for s in json.loads((root / 'selection.json').read_text())
                if s['selected']}
    sweep = read(root / 'sweep.csv')
    episodes = read(root / 'episodes.csv')
    summary = read(root / 'summary.csv')
    folder = root / 'charts'
    folder.mkdir(exist_ok=True)
    charts = {}
    for env in TASKS:
        if not plan['smoke']:
            seed_scores = []
            for method in METHODS:
                runs = [r for r in summary if r['env'] == env and r['method'] == method]
                seed_scores.append(([int(r['replicate']) for r in runs],
                                    [float(r['mean_reward']) for r in runs]))
            charts[f'{env}-initializations'] = series(seed_scores, f'{env} | Mean test return',
                                                      'Training replicate')
        tests = [[r for r in episodes if r['env'] == env and r['method'] == method
                  and r['replicate'] == '0'] for method in METHODS]
        for field, label in [('steps', 'Episode length in steps'), ('duration_ms', 'Test time in ms')]:
            xy = [([int(r['episode']) for r in rows], [float(r[field]) for r in rows]) for rows in tests]
            charts[f'{env}-{field}'] = series(xy, f'{env} | {label}', 'Test episode')
        traces(folder, env, charts[f'{env}-steps'], charts[f'{env}-duration_ms'])
        validation = []
        training = []
        for method in METHODS:
            item = selected[env, method]
            data = json.loads((root / item['folder'] / 'history.json').read_text())
            validation.append(([r['decisions'] for r in data['history']],
                               [r['validation'] for r in data['history']]))
            scores = [v[0] for v in data['training']]
            smooth = [float(np.mean(scores[max(0, i-19):i+1])) for i in range(len(scores))]
            training.append((list(range(1, len(scores)+1)), smooth))
        charts[f'{env}-validation'] = series(validation, f'{env} | Validation return', 'Decisions')
        charts[f'{env}-training'] = series(training, f'{env} | Training return (trailing 20)', 'Episode')
    if not plan['smoke']:
        heatmap(folder, sweep, selected)
    export = {}
    for key, chart in charts.items():
        chart.set_key(key)
        export[key] = dict(spec=chart.spec.config_value, columns=chart.table.columns, data=chart.table.data)
    (folder / 'wandb-panels.json').write_text(json.dumps(export))
    if mode != 'local':
        with wandb.init(project='cmps458-assignment4', mode=mode, dir=str(root.resolve()),
                        name='smoke' if plan['smoke'] else 'native-mountaincar-grid',
                        config={**plan, 'action_repeat': {k: v[0] for k, v in TASKS.items()},
                                'decision_budget': {k: 512 if plan['smoke'] else v[1] for k, v in TASKS.items()}},
                        settings=wandb.Settings(disable_git=True, disable_code=True)) as run:
            run.log(charts)
            run.log({p.stem: wandb.Image(str(p)) for p in folder.glob('*.png')})
            for label, rows in [('sweep', sweep), ('results', summary)]:
                data = [[float(v) if k not in ('env', 'method', 'folder') else v for k, v in row.items()]
                        for row in rows]
                run.log({label: wandb.Table(columns=list(rows[0]), data=data)})
            movies = {f'demo/{p.stem}': wandb.Video(str(p), format='mp4')
                      for p in sorted((root / 'videos').glob('*.mp4'))}
            if movies:
                run.log(movies)
            if (root / 'benchmark.csv').exists():
                rows = read(root / 'benchmark.csv')
                run.log({'serial_timing': wandb.Table(columns=list(rows[0]),
                                                     data=[list(r.values()) for r in rows])})
            print(run.url if mode == 'online' else run.dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--mode', choices=['local', 'offline', 'online'], default='offline')
    args = parser.parse_args()
    build(args.out, args.mode)
