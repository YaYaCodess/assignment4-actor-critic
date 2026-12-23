# Policy gradients in classic control

CMPS458 · Assignment 4 · Feras Ashraf and Yahia Ayman

[Read the report](REPORT.pdf) · [Browse the Markdown version](REPORT.md) · [Open the public W&B report](https://forge.coreweave.com/wandb/yahia182004-cairo-university/cmps458-assignment4/reports/Assignment-4-Policy-gradients-in-classic-control--VmlldzoxODQ2ODY2Mw==?accessToken=k4h5qxv2ael3v5vyl6r3jd46sfmv04dne9wu7ya2su67ziqv8bhhz2o1wnuw5jrn) · [See all test episodes](results/episodes.csv)

We implemented discrete Soft Actor-Critic (SAC), clipped Proximal Policy Optimization (PPO) and Advantage Actor-Critic (A2C) directly in PyTorch. The experiment includes 108 grid trials, 36 additional training runs for finalists and 100 tests for each of 27 selected actors.

## What we found

Higher native return is better in each row. Values average the three training seeds, with 100 held-out episodes per seed. Each video uses the original sweep seed's selected policy and a separate demonstration start.

| Task | PPO | A2C | SAC | Recordings |
| --- | ---: | ---: | ---: | --- |
| CartPole-v1 | 396.97 | 214.52 | 399.70 | [PPO](results/videos/CartPole-v1-PPO.mp4) · [A2C](results/videos/CartPole-v1-A2C.mp4) · [SAC](results/videos/CartPole-v1-SAC.mp4) |
| Acrobot-v1 | −94.28 | −102.22 | −109.18 | [PPO](results/videos/Acrobot-v1-PPO.mp4) · [A2C](results/videos/Acrobot-v1-A2C.mp4) · [SAC](results/videos/Acrobot-v1-SAC.mp4) |
| MountainCar-v0 | −124.07 | −152.01 | −131.77 | [PPO](results/videos/MountainCar-v0-PPO.mp4) · [A2C](results/videos/MountainCar-v0-A2C.mp4) · [SAC](results/videos/MountainCar-v0-SAC.mp4) |

### Reading the videos

Each clip shows the running state and holds the final outcome for three seconds. The bottom counter gives the same actor’s success count on held-out starts. For Acrobot, watch the pink free tip cross the orange line. The goal requires a height strictly greater than +1. The original [Gymnasium RecordVideo files](results/recordings/) are also available.

Compare [A2C reaching the flag in 118 steps](results/videos/MountainCar-v0-A2C.mp4) with [the same policy timing out on test 8](results/videos/MountainCar-v0-A2C-timeout.mp4). The timeout is an existing test with seed 8008049, counted once in the results.

MountainCar illustrates why we recorded every test outcome. The A2C video shows a successful climb. That same checkpoint timed out on 52 of the 100 test starts.

![MountainCar held-out steps and test durations](results/charts/MountainCar-v0.png)

Also see the [CartPole](results/charts/CartPole-v1.png) and [Acrobot](results/charts/Acrobot-v1.png) duration figures and the [validation grid](results/charts/grid.png).

## Run it locally

Use Python 3.12. The included results and videos can be viewed without installing anything. The commands below use a POSIX shell. On Windows, activate the virtual environment with `.venv\Scripts\Activate.ps1`.

```bash
git clone --branch assignment-4 https://github.com/YaYaCodess/assignment4-actor-critic.git
cd assignment4-actor-critic
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python verify.py
```

Run `python verify.py --replay` to reproduce 540 finalist validation episodes, 2,700 held-out tests and the outcomes of all nine demonstration starts. The verifier checks the saved videos separately for frame count and visible content. The original CPU runs used macOS arm64. Floating-point differences across platforms can change greedy action choices. Timing is machine-dependent.

### Quick end-to-end check

```bash
python train.py --smoke --workers 2
python select_models.py --out smoke
python evaluate.py --out smoke
python charts.py --out smoke --mode local
```

The smoke run uses 512 decisions, one setting and two test starts per agent. Its output stays in `smoke/`. Use `--no-video` on the evaluation command to skip recording.

### Reproduce the full experiment

```bash
python train.py --out rerun --workers 4
python select_models.py --out rerun --workers 4
python evaluate.py --out rerun
python benchmark.py --out rerun
python charts.py --out rerun --mode local
python verify.py --out rerun --replay
```

Training resumes completed jobs in the specified folder. Use a fresh output path after changing code or settings. The default full output folder is `results/`, which already contains the reported runs. Evaluation and benchmarking replace their respective CSVs. Running the steps above in `rerun/` preserves the originals.

The chart script generates W&B custom line panels and Matplotlib figures from the saved data. The default mode also logs them to the local W&B service offline. Use `--mode local` to generate files without the service, or `--mode online` with your own authenticated W&B workspace to upload a new run. No W&B login is needed for training, evaluation or local plotting.

## Experiment design

| Task | Steps per decision, at most | Decision budget | Initial seed | First test seed |
| --- | ---: | ---: | ---: | ---: |
| CartPole-v1 | 1 | 32,768 | 42 | 4,000,042 |
| Acrobot-v1 | 4 | 16,384 | 7,042 | 4,007,042 |
| MountainCar-v0 | 20 | 8,192 | 8,042 | 8,008,042 |

- Eight collectors get consecutive initial seeds. Refits offset these by 20,000 and 40,000. The ten validation starts begin at the original seed plus 100,000. The 100 test starts are consecutive. Demonstrations use the first test seed plus 10,000.
- The grid crosses discounts 0.5, 0.7, 0.9 and 0.99 with Adam rates 0.001, 0.0001 and 0.00001. Checkpoints are ranked on greedy validation return every quarter of the budget. The two best settings per group are retrained twice at their chosen lengths. Their three-seed mean validation returns determine the winner. Ties preserve the screening order.
- Actions are held during training, validation, tests and recording. The discount is per decision. Only the learning update divides the sum of native rewards by the task's fixed repeat count. Metrics count individual simulator steps and unscaled rewards.
- CartPole observations are divided by [2.4, 3, 0.21, 3.5]. Acrobot trigonometric components stay unchanged and velocities are divided by 5 and 10. MountainCar inputs are (position + 0.3) / 0.9 and velocity / 0.07.

## Code and evidence

| File | Purpose |
| --- | --- |
| [agents.py](agents.py) | Advantage traces, PPO clipping, A2C, discrete SAC and replay |
| [environments.py](environments.py) | Gymnasium collectors, observation transforms, success rules and RecordVideo |
| [train.py](train.py) and [select_models.py](select_models.py) | Grid, validation, repeated fits and selection |
| [evaluate.py](evaluate.py) and [benchmark.py](benchmark.py) | Checkpoint evaluation, demonstrations and serial timings |
| [video_results.py](video_results.py) | Renders each frame and its measurements together from the same simulator state. Run `python video_results.py` to rebuild the clips. |
| [charts.py](charts.py) | W&B panels, figures and logging |
| [test_project.py](test_project.py) and [verify.py](verify.py) | Unit tests, integrity checks and replay |
| [Sweep](results/sweep.csv) and [selection](results/selection.json) | All grid scores, finalists, seed scores and actor paths |
| [Trial folders](results/trials/) and [refits](results/refits/) | Actor weights, configuration, validation history and completed training episodes as [return, steps] |
| [Summary](results/summary.csv) and [benchmark](results/benchmark.csv) | Per-seed test metrics and original concurrent times, plus the serial timings used in the report |
| [Demonstrations](results/demos.csv) and [W&B panels](results/charts/wandb-panels.json) | Independent replay outcomes and portable chart definitions with data |
