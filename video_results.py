"""Synchronize replay frames with simulator telemetry and hold the final result."""
import csv
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import imageio_ffmpeg as ffmpeg
import torch
from importlib.util import find_spec
from PIL import Image, ImageDraw, ImageFont

from environments import TASKS, features
from evaluate import load_actor, record

FONT = Path(find_spec('matplotlib').origin).parent / 'mpl-data/fonts/ttf'
FONTS = {n: ImageFont.truetype(str(FONT / ('DejaVuSans-Bold.ttf' if n > 20 else 'DejaVuSans.ttf')), n)
         for n in (18, 20, 24, 28, 36, 42)}
INK = '#132635'
GREEN = '#007451'
RED = '#b32d20'


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def trajectory(actor, row):
    """Replay every native action for telemetry, independently checking the logged result."""
    name = row['env']
    # Decoding the raw MP4 can shift the image relative to the state.
    # Render the same simulation states directly to keep the overlay synchronized.
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    env = gym.make(name, render_mode='rgb_array')
    try:
        seed = int(row['seed'])
        obs, _ = env.reset(seed=seed)
        sampled = row.get('action_rule') == 'sampled'
        action_rng = torch.Generator().manual_seed(seed) if sampled else None
        states = [obs]
        yield obs, Image.fromarray(env.render())
        score = 0
        while True:
            if (len(states)-1) % TASKS[name][0] == 0:
                logits = actor(torch.from_numpy(features(name, obs)))
                if sampled:
                    action = torch.multinomial(logits.softmax(-1), 1, generator=action_rng).item()
                else:
                    action = logits.argmax().item()
            obs, reward, term, trunc, _ = env.step(action)
            score += reward
            states.append(obs)
            yield obs, Image.fromarray(env.render())
            if term or trunc:
                break
        assert len(states) == int(row['steps']) + 1 and score == float(row['reward'])
        assert str(bool(term)) == row['terminated'] and str(bool(trunc)) == row['truncated']
    finally:
        env.close()


def panel(frame, state, row, stats, step):
    name = row['env']
    final = step == int(row['steps'])
    passed = row['success'] == 'True'
    color = (GREEN if passed else RED) if final else INK
    canvas = Image.new('RGB', (1040, 600), 'white')
    draw = ImageDraw.Draw(canvas)
    def label(x, y, text, size=24, fill=INK):
        draw.text((x, y), text, font=FONTS[size], fill=fill)

    canvas.paste(frame.resize((600, round(600 * frame.height/frame.width))),
                 (0, 0 if name == 'Acrobot-v1' else 100))
    if name == 'Acrobot-v1':
        # The Gymnasium renderer spans 4.4 link lengths, centered on the pivot.
        c1, s1, c2, s2 = map(float, state[:4])
        height = -c1 - (c1*c2 - s1*s2)
        horizontal = s1 + s1*c2 + c1*s2
        scale = 600/4.4
        x, y = 300 + scale*horizontal, 300 - scale*height
        line = round(300 - scale)
        draw.line((0, line, 599, line), fill='#9a4e00', width=4)
        label(14, line-30, 'TARGET   +1.00', 18, '#884300')
        draw.ellipse((x-11, y-11, x+11, y+11), fill='#cb2553', outline='white', width=3)
        goal, metric = 'Tip above +1.00', f'Tip height   {height:+.3f}'
        note = 'Tip cleared the line' if passed else 'Target missed'
    elif name == 'MountainCar-v0':
        goal, metric = 'Reach position +0.50', f'Position   {state[0]:+.3f}'
        note = 'Flag reached' if passed else 'Time limit reached'
    else:
        goal, metric = 'Balance for 500 steps', f'Pole tilt   {math.degrees(state[2]):+.1f} degrees'
        note = 'Balanced for 500 steps' if passed else 'Balance lost'

    draw.rectangle((600, 0, 1039, 599), fill='#f1f4f6')
    draw.rectangle((600, 0, 1039, 120), fill=color)
    label(626, 14, name, 24, 'white')
    label(624, 49, row['method'], 42, 'white')
    label(626, 142, 'OBJECTIVE', 18)
    label(626, 168, goal, 28)
    label(626, 215, metric, 24)
    label(626, 257, f"Step {step} / {row['steps']}", 24)
    draw.rectangle((626, 301, 1012, 309), fill='#ced7df')
    draw.rectangle((626, 301, 626+386*step/int(row['steps']), 309), fill=color)
    status = 'SUCCESS' if passed else ('TIMEOUT' if row['truncated']=='True' else 'FAILED')
    label(624, 333, status if final else 'IN PROGRESS', 36, color)
    label(626, 385, note if final else 'Watch the live state', 24, color)
    label(626, 429, f"Return {float(row['reward']):g}" if final else f"Start seed {row['seed']}", 20)
    draw.line((626, 474, 1012, 474), fill='#bccad4', width=2)
    label(626, 495, 'SAME POLICY  /  HELD-OUT TESTS', 18)
    label(626, 528, f"{stats['successes']} / {stats['tests']} successes", 28)
    return canvas


def annotate(raw, output, actor, row, stats):
    states = trajectory(actor, row)
    frames = ffmpeg.read_frames(str(raw))
    info = next(frames)
    fps = round(info['fps'])
    frames.close()
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / output.name
        writer = ffmpeg.write_frames(str(path), (1040, 600), fps=fps, codec='libx264',
                                     macro_block_size=1, output_params=['-movflags', '+faststart'])
        writer.send(None)
        try:
            for step, (state, frame) in enumerate(states):
                assert frame.size == info['size']
                result = panel(frame, state, row, stats, step).tobytes()
                writer.send(result)
            for _ in range(3*fps):
                writer.send(result)
        finally:
            writer.close()
            states.close()
        path.replace(output)


def build(root):
    selected = {(m['env'], m['method']): m for m in json.loads((root/'selection.json').read_text())
                if m['selected']}
    stats = {(r['env'], r['method']): r for r in read(root/'summary.csv') if r['replicate']=='0'}
    demos = read(root/'demos.csv')
    raw = root/'recordings'
    output = root/'videos'
    output.mkdir(exist_ok=True)
    for row in demos:
        key = row['env'], row['method']
        actor, _ = load_actor(root / selected[key]['folder'])
        name = '-'.join(key)+'.mp4'
        annotate(raw/name, output/name, actor, row, stats[key])
        print(name, flush=True)
    # A successful example alone can hide how often this actor times out.
    failure = next((r for r in read(root/'episodes.csv') if r['env']=='MountainCar-v0'
                    and r['method']=='A2C' and r['replicate']=='0' and r['success']=='False'), None)
    extra = output/'MountainCar-v0-A2C-timeout.mp4'
    if failure:
        key = failure['env'], failure['method']
        actor, _ = load_actor(root / selected[key]['folder'])
        with TemporaryDirectory() as tmp:
            record(actor, key[0], int(failure['seed']), Path(tmp), key[1])
            annotate(Path(tmp)/'MountainCar-v0-A2C.mp4', extra, actor, failure, stats[key])
        print('Timeout example', failure['seed'])
    elif extra.exists():
        extra.unlink()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results'))
    torch.set_num_threads(1)
    build(parser.parse_args().out)
