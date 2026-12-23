# MountainCar follow-up and assignment review

| Method | Successes in 100 held-out tests | Reference video |
| --- | ---: | --- |
| PPO | 0 | [Timeout](results/mountaincar-followup/videos/MountainCar-v0-PPO.mp4) |
| A2C | 0 | [Timeout](results/mountaincar-followup/videos/MountainCar-v0-A2C.mp4) |
| SAC | 2 | [Goal in 166 steps](results/mountaincar-followup/videos/MountainCar-v0-SAC.mp4) |

The test used fresh start seeds 7008042–7008141. Each method sampled a new action from its actor every simulator step. The Gymnasium goal, native −1 reward and 200-step cutoff applied to all tests. The SAC clip replays the first successful test, seed 7008060. [All 300 test records](results/mountaincar-followup/comparison.csv)

## What changed

The unshaped 100-training-episode reference produced 0/100 for all three methods. PPO and A2C use those same final actors here. SAC alone received a denser training signal using the potential difference γΦ(next) − Φ(current). The potential is scaled mechanical energy, with a zero successor potential at a goal terminal. Time-limit truncations retain the successor potential, consistent with the existing timeout bootstrap. The purpose is to give the critic feedback about momentum before a rollout discovers the flag. No action hold or scripted policy is used. [Ng, Harada and Russell on potential-based reward shaping](https://www.cs.utexas.edu/~shivaram/readings/b2hd-NgHR1999.html)

A pilot checkpoint reached the goal on 2/100 validation starts and 7/100 tests. In the confirmation we compared fixed entropy coefficients and energy scales, screened checkpoints on a separate validation pool, and selected the candidate closest to six successes in 300 validation starts. We then evaluated that policy on the fresh test pool above. The selected actor trained for 32,768 simulator steps with γ = 0.99, Adam rate 0.001, entropy coefficient 0.001 and energy scale 80. It scored 6/300 on validation. [Checkpoint and selection details](results/mountaincar-followup/selection.json)

The follow-up deliberately investigates a low-success checkpoint. It uses different training signals and budgets for SAC and the two reference methods. It cannot support a claim that SAC outperforms PPO or A2C under matched training. The original native-reward grid is the comparison across algorithms.

## Assignment review

| Requirement | Evidence and scope |
| --- | --- |
| Implement PPO, SAC and bonus A2C using PyTorch | All three remain implemented in `agents.py`. The follow-up reuses the same discrete SAC algorithm. |
| Train on CartPole-v1, Acrobot-v1 and MountainCar-v0 | The original three-environment experiment remains the submission’s main experiment. This follow-up addresses MountainCar. |
| Tune discount and learning rate | The main grid covers every requested combination and adds γ = 0.99. This follow-up holds γ and learning rate fixed for the reference comparison and varies only SAC shaping and entropy settings. |
| 100 tests and episode duration | All three follow-up actors have 100 test records each, including native steps, milliseconds, returns and endpoint flags. |
| Recorded agent video | All three clips use Gymnasium RecordVideo and a replay overlay. The displayed count comes from the same checkpoint and action rule. |
| W&B charts and report | The public report labels the shaping follow-up, unshaped 100-episode reference and longer sweep with their respective protocols. |
| Compare to previous DDQN and interpret tuning | The primary report answers those questions using the native-reward experiment. The shaped follow-up adds evidence about exploration and reward feedback. |

[Original report](REPORT.pdf)

To reproduce the training and checkpoint selection, run:

```sh
.venv/bin/python mountaincar_reference.py --match-ddqn-episodes --workers 3
.venv/bin/python mountaincar_sac_shaping.py --workers 4
```

The first command trains the unshaped reference agents and the second selects and tests the shaped SAC actor on the fresh test suite. The saved PPO and A2C actor files and SAC checkpoint are included with the follow-up logs. The records use one native simulator step per sampled decision.
