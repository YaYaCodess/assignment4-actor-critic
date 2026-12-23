# Policy gradients in classic control

**CMPS458 · Assignment 4 · Fall 2026**

Feras Ashraf and Yahia Ayman

PPO led Acrobot across three training seeds. SAC led CartPole by 2.73 points over PPO, a small gap compared with variation across runs. MountainCar had 400 successes across 900 tests. A2C trained fastest at equal decision budgets in all three tasks.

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
| MountainCar | PPO | −134.87 | −151.67 | −134.46 | −140.33 ± 8.02 | 281 |
| MountainCar | A2C | −167.26 | −165.02 | −200.00 | −177.43 ± 15.99 | 119 |
| MountainCar | SAC | −200.00 | −200.00 | −200.00 | −200.00 ± 0.00 | 0 |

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

**Primary success counts were PPO 100/100, A2C 51/100, SAC 0/100.** We trained from scratch with a new action choice every simulator step and the native −1 reward per step. Each episode ends at the goal or after 200 steps. A goal termination on the last step counts as success.

| Agent | Full training | To checkpoint | Steps to checkpoint | Test steps | Test ms | Success |
|---|---:|---:|---:|---:|---:|---:|
| PPO | 11.87 s | 8.84 s | 122,880 | 134.87 ± 30.19 | 4.34 ± 1.11 | 100/100 |
| A2C | 6.77 s | 5.07 s | 122,880 | 167.26 ± 32.30 | 5.39 ± 1.29 | 51/100 |
| SAC | 49.56 s | 13.49 s | 40,960 | 200.00 ± 0.00 | 6.71 ± 4.22 | 0/100 |

![MountainCar test steps and elapsed times](results/charts/MountainCar-v0.png)

## Performance and stability

Each trial trained for 163,840 steps. 7 of 36 trials improved on −200 at a validation check. The three-seed success counts were PPO 281/300 · A2C 119/300 · SAC 0/300. A2C varied from 51 to 68 to 0 successes across seeds. SAC’s flat 200-step curve represents consistent failure.

We replayed the same tests to check how far the cars got. Mean maximum positions for the primary actors were PPO +0.530, A2C +0.103, SAC −0.468. The flag is at +0.500. The A2C demo chose right for 47 steps, coast for 23, left for 13 and right for 48. The policy recomputed every action. SAC chose coast on all 200 demo steps. We kept all timeouts in the results.

## Suitability of policy gradients

The car needs to build momentum before climbing. Most exploratory episodes supplied the same −1 reward at every step. Early finishes across the sweep were rare for PPO (714/9,906), A2C (678/9,928) and SAC (0/9,792). A successful sequence can provide a useful advantage signal, but the learned behavior varied across settings. Only 5 of 12 PPO settings and 2 of 12 A2C settings ever beat −200 at validation.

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
| MountainCar | −200.00 | −115.26 | −134.87 | −167.26 | −200.00 |

Each entry is a single checkpoint’s mean native return over 100 tests. The primary actors used the same test seed ranges as the DDQN follow-up. Training methods, Gymnasium versions, decision intervals and budgets differed. This historical comparison cannot isolate an algorithm effect.

**CartPole** reached the same ceiling for all primary actors and the follow-up DDQN. **Acrobot** favored the primary actors by 35.51 to 43.54 points. **MountainCar** favored the DDQN follow-up by 19.61 points over the best primary actor. Its exploration held random actions for up to 30 steps during training. Here the policy chose afresh every step.

## Did the best settings match?

Each entry below gives γ and the Adam learning rate. The original DDQN sweep used 0.99 and 0.0005 for CartPole. All six original DDQN variants tied on Acrobot and MountainCar, so the reported 0.99 and 0.001 baseline there was a tie-break.

| Task | DDQN follow-up | PPO | A2C | SAC |
|---|---|---|---|---|
| CartPole | 0.99 / 1e−3 | 0.70 / 1e−4 | 0.99 / 1e−5 | 0.50 / 1e−3 |
| Acrobot | 0.99 / 5e−4 | 0.99 / 1e−3 | 0.70 / 1e−3 | 0.70 / 1e−3 |
| MountainCar | 0.99 / 1e−3 | 0.50 / 1e−3 | 0.50 / 1e−3 | 0.50 / 1e−3 |

No selected pair matched the DDQN follow-up. Acrobot PPO matched the original tied baseline. On MountainCar, every setting for SAC tied at −200. The selected 0.50 and 1e−3 reflect grid order for those ties. We did not test the 5e−4 learning rate used in the Acrobot follow-up.

DDQN selects the next action with its online Q-network and evaluates it with a target network. A2C and PPO learn directly from current trajectories. SAC reuses experience but optimizes a stochastic policy with an entropy term. These differences change the gradients seen by Adam. In Acrobot, discounting once per four-step torque also changes the effective horizon compared with DDQN.

Historical scores and settings come from the original DDQN sweep and matched episode-100 results in our CMPS458 Assignment 3 report. All policy-gradient results come from the new experiment.

---

# How the agents learn

## Shared design

Each policy maps scaled observations through two 64-unit tanh layers to two or three categorical logits. Training samples actions and evaluation takes the largest logit. Critics use separate parameters. We used Adam, orthogonal initialization, gradient norm clipping at 1 and eight synchronous environments. The serial benchmark used one PyTorch CPU thread on macOS arm64. Each grid rate applies to both actor and critic optimizers.

CartPole and MountainCar choose every step. Acrobot holds torque for up to four steps. We sum rewards over each action hold and divide by the fixed repeat count for learning, even for a partial final hold. The discount applies once per decision. This defines a decision-level objective with a positive reward scaling. It differs from discounting every simulator step. All reported returns and lengths use the original unscaled simulator outputs. Every hold ends immediately at termination or truncation.

## A2C and PPO

For a decision with reward r we compute the temporal-difference error δ = r + γ V(next) − V(current), omitting the next value at a true terminal. We bootstrap from the final observation on a time-limit truncation. Both kinds of episode boundary stop the advantage trace. Within a rollout we compute [generalized advantage estimates](https://arxiv.org/abs/1506.02438) backwards using A(t) = δ(t) + γλ A(t+1), with zero continuation at boundaries and the rollout end. Returns for critic regression use the original advantage plus the old value. Only the actor uses standardized advantages.

**A2C** takes one synchronous update on up to five decisions per environment. With trace parameter λ = 1, this gives a bootstrapped multi-step advantage. We minimize negative log probability times the detached advantage.

**PPO** uses 32 decisions per environment, λ = 0.95 and four shuffled passes in minibatches of 64. For the chosen action, ρ is the new probability divided by the frozen rollout probability. The [clipped PPO objective](https://arxiv.org/abs/1707.06347) maximizes the smaller of ρA and clip(ρ, 0.8, 1.2)A. Both methods use half squared value error and an entropy bonus of 0.01.

## Discrete SAC

All tasks have discrete actions. Following [Christodoulou’s discrete SAC formulation](https://arxiv.org/abs/1910.07207), we sum over actions exactly. The next-state soft value averages the smaller target critic output minus 0.05 log π under the current policy. Each critic regresses the sampled action value toward reward plus discounted soft value, with zero bootstrap on termination. The actor maximizes the same soft expectation with current critics held fixed.

We use two ReLU critics, a 50,000-transition replay buffer, 256 initial uniform actions, batches of 128 and one update per eight new decisions after warm-up. Each target critic moves 1% toward its current critic after each update.

## Course references and scope

CMPS458 Lecture 05, slides 8–11 and 23–25 cover TD errors and bootstrapping. Lecture 06, slides 42–47 cover DDQN. Lecture 08, slides 50–54 cover advantage actor-critic. Lecture 09, slides 34–45 and 53–61 cover SAC and clipped PPO. We used the discrete alternative identified on slide 42. Lecture 10 distinguishes model-based planning from these model-free methods.
