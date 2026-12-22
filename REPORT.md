# Policy gradients in classic control

**CMPS458 · Assignment 4 · Fall 2026**

Feras Ashraf and Yahia Ayman

PPO gave the highest mean return across three training seeds on Acrobot and MountainCar. SAC led CartPole by 2.73 return points over PPO, a small gap compared with the spread across runs. A2C trained fastest at equal decision budgets in all three tasks.

## What changed when we trained again?

Each selected configuration produced three actors. We tested each actor on the same 100 held-out starts for its task. The first three score columns give mean native return for each actor. The next column summarizes those three means. Higher is better throughout.

| Task | Agent | Primary | Refit 1 | Refit 2 | Mean ± SD | Successes / 300 |
|---|---|---:|---:|---:|---:|---:|
| CartPole | PPO | 500.00 | 345.52 | 345.38 | 396.97 ± 72.86 | 102 |
| CartPole | A2C | 500.00 | 75.73 | 67.82 | 214.52 ± 201.89 | 100 |
| CartPole | SAC | 500.00 | 199.10 | 500.00 | 399.70 ± 141.85 | 200 |
| Acrobot | PPO | −93.80 | −99.13 | −89.92 | −94.28 ± 3.78 | 300 |
| Acrobot | A2C | −91.78 | −97.32 | −117.57 | −102.22 ± 11.08 | 297 |
| Acrobot | SAC | −99.81 | −101.93 | −125.79 | −109.18 ± 11.78 | 300 |
| MountainCar | PPO | −115.86 | −134.58 | −121.76 | −124.07 ± 7.81 | 300 |
| MountainCar | A2C | −164.71 | −130.90 | −160.43 | −152.01 ± 15.03 | 185 |
| MountainCar | SAC | −131.32 | −130.47 | −133.52 | −131.77 ± 1.29 | 300 |

## How to read the results

**Stability has two meanings.** The table measures sensitivity to retraining. The following figures measure sensitivity to starting state for each primary actor. Primary always means the original sweep seed. We kept that designation even when another seed did better. All standard deviations are descriptive population SDs.

**Training time** comes from one sequential CPU rerun per selected configuration. Full time compares methods at the same decision budget within a task. Checkpoint time measures the portion needed to reach the saved policy. We excluded validation, initialization, disk writes and recording. All nine reruns reproduced the original saved actor weights exactly.

**Test duration** includes both native environment steps and unrendered milliseconds after reset. Different start states can change the path and its length. Processor load also changes milliseconds. The 2,700 episodes represent 27 trained policies and 100 starts per task, with starts reused for comparison. All three training seeds contributed to model selection through validation. The test starts were held out. These results describe the selected runs and give limited evidence about new training seeds.

---

# CartPole-v1

**All three primary policies balanced for 500 steps on every test.** A successful episode reached the time limit without a failure termination. One action lasted one step. The return equals the episode length.

| Agent | Full training | To checkpoint | Steps to checkpoint | Test steps | Test ms | Success |
|---|---:|---:|---:|---:|---:|---:|
| PPO | 2.30 s | 1.72 s | 24,576 | 500 ± 0 | 14.50 ± 1.13 | 100/100 |
| A2C | 1.35 s | 0.68 s | 16,384 | 500 ± 0 | 17.34 ± 2.55 | 100/100 |
| SAC | 6.90 s | 1.65 s | 8,192 | 500 ± 0 | 13.73 ± 0.24 | 100/100 |

![CartPole test steps and elapsed times](results/charts/CartPole-v1.png)

## Why the tie matters

The flat step curves show a ceiling effect. The primary checkpoints cannot score above 500, even if some tolerate larger disturbances. The measured milliseconds vary despite identical lengths. All three deployed actors have the same architecture, so these timing differences tell us little about the training algorithm.

SAC reached its selected checkpoint in the fewest interactions. Its full 32,768-decision run took the longest. It updates two critics and the actor after each batch of eight transitions. A2C took the least time, but its two refits lost balance after 75.73 and 67.82 steps on average. PPO showed the smallest spread across training runs.

## Suitability of policy gradients

Pushing left or right earns the same immediate reward, but one direction can keep the pole upright longer. SAC estimates each action’s value directly with Q(s, a). PPO and A2C use a state-value critic V(s) to estimate whether a sampled action did better than expected. Both approaches can use the pole’s angle and angular velocity to learn corrective actions. Still, the selected SAC run scored 500 at the first validation check and 258.6 at the second. Saving a validation checkpoint mattered.

---

# Acrobot-v1

**A2C was quickest to the target on the primary seed. PPO was more consistent across training seeds.** The goal is to swing the free end above the target height. Reaching it earns zero on the final step. Each earlier step costs one point, so a 95-step success earns −94. A timeout earns −500.

| Agent | Full training | To checkpoint | Steps to checkpoint | Test steps | Test ms | Success |
|---|---:|---:|---:|---:|---:|---:|
| PPO | 3.40 s | 1.68 s | 32,427 | 94.80 ± 21.32 | 3.85 ± 0.85 | 100/100 |
| A2C | 2.97 s | 2.24 s | 48,873 | 92.78 ± 23.22 | 3.82 ± 1.00 | 100/100 |
| SAC | 5.65 s | 5.65 s | 65,354 | 100.81 ± 20.22 | 4.19 ± 0.84 | 100/100 |

![Acrobot test steps and elapsed times](results/charts/Acrobot-v1.png)

## Performance and stability

All three primary policies reached the target. A2C finished 2.02 steps sooner than PPO on average, a small difference beside the roughly 20-step spread within each policy. SAC had the tightest primary step distribution and the longest mean episode. The full budget was 16,384 decisions per agent.

The primary result changes when we include the refits. PPO finished every trial and had the smallest between-seed SD of mean return, 3.78. The A2C refits averaged −97.32 and −117.57. Three timeouts contributed to the second refit’s lower return. Across all three seeds, PPO led A2C by 7.94 return points.

## Suitability of policy gradients

A useful torque can initially move the tip away from the target while building energy for a later swing. A value baseline can credit actions that improve the expected remaining time. We held each torque for up to four steps to make sustained swings easier to explore. This limits how often the policy can reverse direction. Without an ablation, we cannot separate that effect from the optimizer’s contribution.

---

# MountainCar-v0

**PPO was fastest to the flag on average. SAC’s mean changed least across training seeds.** Every native step costs one point. The episode ends at the goal or at 200 steps. We counted only a goal termination as success, including a goal on the last step.

| Agent | Full training | To checkpoint | Steps to checkpoint | Test steps | Test ms | Success |
|---|---:|---:|---:|---:|---:|---:|
| PPO | 1.46 s | 1.46 s | 157,033 | 115.86 ± 10.43 | 0.85 ± 0.08 | 100/100 |
| A2C | 1.27 s | 1.27 s | 161,203 | 164.71 ± 37.46 | 1.13 ± 0.25 | 48/100 |
| SAC | 2.61 s | 2.61 s | 160,864 | 131.32 ± 32.30 | 0.91 ± 0.22 | 100/100 |

![MountainCar test steps and elapsed times](results/charts/MountainCar-v0.png)

## Performance and stability

All three selections used the full 8,192 decisions. PPO needed 15.46 fewer steps than SAC on average for the primary actor. SAC’s individual episodes varied more, yet its three mean returns were within 3.05 points of each other. Both reached the flag on all 300 starts across training seeds.

The A2C video shows a successful 118-step episode. The figure shows 52 timeouts for that same policy. Including timeouts prevents the average from favoring an agent that only succeeds from easier starts.

## Suitability of policy gradients

Pushing directly uphill often stalls the car. Building momentum requires pushing away from the goal first. When every trajectory times out, their undiscounted totals are identical and the actor has little information about better actions. We held actions for up to 20 steps to explore sustained pushes. PPO and SAC worked well under this constraint. The results do not establish how they would perform with a fresh decision every step.

---

# Selecting the hyperparameters

For every task and algorithm, we crossed the three requested discounts (0.5, 0.7, 0.9) with the three Adam learning rates (0.001, 0.0001, 0.00001). We added γ = 0.99 at all three rates to test a longer horizon. At γ = 0.90 a reward 20 decisions away carries about 12% of its value. At 0.99 it carries about 82%. The grid contains 108 trials.

![Validation results by discount and learning rate](results/charts/grid.png)

We evaluated the greedy policy every quarter of the budget on ten fixed validation starts. Each cell shows the best checkpoint, taking the earliest on a tie. Tied configurations were ranked by the average of all four checks, then earlier checkpoint and grid order.

We retrained the top two configurations per group with two additional seeds each at the original checkpoint length. We chose the higher mean validation return over all three training seeds. These 36 refits changed some choices. For example, Acrobot PPO at γ = 0.7 initially beat 0.99 by 0.4 points, but one refit fell to −429.1. We selected 0.99 because its three-seed mean was −86.7 versus −199.6. The test starts played no role in selection.

---

# Comparison with DDQN

The earlier assignment reported two DDQN experiments. The original sweep selected a configuration by validation. A separate 100-episode follow-up changed several settings together and performed much better. We compare both to avoid drawing conclusions from a weak baseline alone.

| Task | DDQN sweep | DDQN follow-up | PPO | A2C | SAC |
|---|---:|---:|---:|---:|---:|
| CartPole | 22.14 | 500.00 | 500.00 | 500.00 | 500.00 |
| Acrobot | −500.00 | −135.32 | −93.80 | −91.78 | −99.81 |
| MountainCar | −200.00 | −115.26 | −115.86 | −164.71 | −131.32 |

Each entry is a single checkpoint’s mean native return over 100 tests. The primary actors used the same test seed ranges as the DDQN follow-up. Training methods, Gymnasium versions, decision intervals and budgets differed. This historical comparison cannot isolate an algorithm effect.

**CartPole** reached the same ceiling for all primary actors and the follow-up DDQN. **Acrobot** favored the primary actors by 35.51 to 43.54 return points over the follow-up. **MountainCar** favored the follow-up DDQN over PPO by just 0.60 steps on average. DDQN chose an action every test step while our actors committed to longer pushes. That difference alone could affect the finishing time.

## Did the best settings match?

Each entry below gives γ and the Adam learning rate. The original DDQN sweep used 0.99 and 0.0005 for CartPole. All six original DDQN variants tied on Acrobot and MountainCar, so the reported 0.99 and 0.001 baseline there was a tie-break.

| Task | DDQN follow-up | PPO | A2C | SAC |
|---|---|---|---|---|
| CartPole | 0.99 / 1e−3 | 0.70 / 1e−4 | 0.99 / 1e−5 | 0.50 / 1e−3 |
| Acrobot | 0.99 / 5e−4 | 0.99 / 1e−3 | 0.70 / 1e−3 | 0.70 / 1e−3 |
| MountainCar | 0.99 / 1e−3 | 0.90 / 1e−3 | 0.99 / 1e−3 | 0.70 / 1e−3 |

Only MountainCar A2C matched the follow-up pair exactly. Acrobot PPO and MountainCar A2C matched the original tied baseline. The grid did not include 5e−4, so neither comparison can rule out that rate. Seven of nine selections used 1e−3, the upper boundary of the search. Only the two finalists per group were retrained, and larger rates remain untested.

DDQN selects the next action with its online Q-network and evaluates it with a target network. A2C and PPO learn directly from current trajectories. SAC reuses experience but optimizes a stochastic policy with an entropy term. These differences change the gradients seen by Adam. Also, discounting once per 20-step push assigns a different weight to distant outcomes than discounting every native step.

Historical scores and settings come from the original DDQN sweep and matched episode-100 results in our CMPS458 Assignment 3 report. All policy-gradient results come from the new experiment.

---

# How the agents learn

## Shared design

Each policy maps scaled observations through two 64-unit tanh layers to two or three categorical logits. Training samples actions and evaluation takes the largest logit. Critics use separate parameters. We used Adam, orthogonal initialization, gradient norm clipping at 1 and eight synchronous environments. The serial benchmark used one PyTorch CPU thread on macOS arm64. Each grid rate applies to both actor and critic optimizers.

We sum rewards over each action hold and divide by the fixed repeat count for learning, even for a partial final hold. The discount applies once per decision. This defines a decision-level objective with a positive reward scaling. It differs from discounting every simulator step. All reported returns and lengths use the original unscaled simulator outputs. Every hold ends immediately at termination or truncation.

## A2C and PPO

For a decision with reward r we compute the temporal-difference error δ = r + γ V(next) − V(current), omitting the next value at a true terminal. We bootstrap from the final observation on a time-limit truncation. Both kinds of episode boundary stop the advantage trace. Within a rollout we compute [generalized advantage estimates](https://arxiv.org/abs/1506.02438) backwards using A(t) = δ(t) + γλ A(t+1), with zero continuation at boundaries and the rollout end. Returns for critic regression use the original advantage plus the old value. Only the actor uses standardized advantages.

**A2C** takes one synchronous update on up to five decisions per environment. With trace parameter λ = 1, this gives a bootstrapped multi-step advantage. We minimize negative log probability times the detached advantage.

**PPO** uses 32 decisions per environment, λ = 0.95 and four shuffled passes in minibatches of 64. For the chosen action, ρ is the new probability divided by the frozen rollout probability. The [clipped PPO objective](https://arxiv.org/abs/1707.06347) maximizes the smaller of ρA and clip(ρ, 0.8, 1.2)A. Both methods use half squared value error and an entropy bonus of 0.01.

## Discrete SAC

All tasks have discrete actions. Following [Christodoulou’s discrete SAC formulation](https://arxiv.org/abs/1910.07207), we sum over actions exactly. The next-state soft value averages the smaller target critic output minus 0.05 log π under the current policy. Each critic regresses the sampled action value toward reward plus discounted soft value, with zero bootstrap on termination. The actor maximizes the same soft expectation with current critics held fixed.

We use two ReLU critics, a 50,000-transition replay buffer, 256 initial uniform actions, batches of 128 and one update per eight new decisions after warm-up. Each target critic moves 1% toward its current critic after each update.

## Course references and scope

CMPS458 Lecture 05, slides 8–11 and 23–25 cover TD errors and bootstrapping. Lecture 06, slides 42–47 cover DDQN. Lecture 08, slides 50–54 cover advantage actor-critic. Lecture 09, slides 34–45 and 53–61 cover SAC and clipped PPO. We used the discrete alternative identified on slide 42. Lecture 10 distinguishes model-based planning from these model-free methods.
