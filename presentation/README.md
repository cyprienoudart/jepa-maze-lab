# Presentation: planning with a JEPA world model, PLDM reproduced small

The final deck of the jepa-maze-lab mini-project, a text summary of it, and the source paper, whose license allows redistribution.

| File | Content |
|---|---|
| [`jepa-maze-lab-deck.pdf`](jepa-maze-lab-deck.pdf) | Final deck, 35 slides, in French. Every slide with a number cites its source in the footer: the task and commit that reproduce it, or the section of the paper. |
| [`papers/sobal-2025-pldm.pdf`](papers/sobal-2025-pldm.pdf) | Sobal, Zhang, Cho, Balestriero, Rudner, LeCun, *Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models*. CC BY 4.0, unchanged copy of arXiv:2502.14819v4. <https://arxiv.org/abs/2502.14819> |

Not included, because they are under the default arXiv license (non-exclusive license to distribute, which does not allow redistribution by third parties). Our GCIQL and GCBC baselines follow them:

- Park, Frans, Eysenbach, Levine, *OGBench: Benchmarking Offline Goal-Conditioned RL*, ICLR 2025, arXiv:2410.20092. <https://arxiv.org/abs/2410.20092> (GCIQL and GCBC settings)
- Kostrikov, Nair, Levine, *Offline Reinforcement Learning with Implicit Q-Learning*, arXiv:2110.06169, 2021. <https://arxiv.org/abs/2110.06169> (IQL, the basis of GCIQL)
- Ghosh, Gupta, Reddy, Fu, Devin, Eysenbach, Levine, *Learning to Reach Goals via Iterated Supervised Learning*, arXiv:1912.06088, 2019. <https://arxiv.org/abs/1912.06088> (goal-conditioned behaviour cloning)

## The problem

Trajectories are recorded once (image, action, next image), with no reward and often poor quality: random walks, short paths. The goal is an agent that goes from an image to a goal image in under 200 steps, with no retraining per task, including on unseen layouts and tasks. Should one learn a policy (offline RL) or learn a world model and plan in it (optimal control)?

## The idea of PLDM

An encoder maps a two-channel 64×64 image (agent, walls) to a latent z; an action-conditioned predictor rolls z forward over H steps; the loss is the distance between predicted and encoded latents. No pixel is reconstructed. Against collapse, VICReg variance and covariance terms, a temporal smoothness term and an optional inverse dynamics term (Two-Rooms weights 4.0 / 6.9 / 0.75 / 0). At test time, MPPI samples action sequences, rolls them out with the predictor and scores them by latent distance to the goal. Changing the task means changing the cost only. On Two-Rooms the paper reports 97.8 % with 3 M good transitions, almost 80 % with a few thousand transitions, about 78 % on fully random data, and PLDM as the only method that generalizes to unseen mazes.

## What we reproduced

Two-Rooms rewritten from scratch (64 px arena, 3 px wall, 9 px door, step norm at most 2.45). Default dataset: 33,334 trajectories × 91 positions = 3,000,060 transitions, von Mises walk (κ = 5), 60 % of good trajectories steered through the door as in the official code. Impala-style conv encoder, D = 256, 2-layer GRU predictor unrolled over 16 steps, 2000 Adam steps (370 s). Benchmark: 100 pairs (seed 1234), 50 crossing the wall and 50 within a room, success within 3 px in 200 steps, MPPI H = 64 with 500 samples, 95 % Wilson intervals.

The regularized JEPA plans: **95 %** [89 ; 98] on the benchmark, against 10 % for the collapsed JEPA and 13 % for a random policy; 92.3 ± 2.3 % over 3 seeds (3.13, e3d1527; 3.5, 25114f6).

## Paper against us

Success rate in %. Paper: ± standard error over 3 seeds. Us: ± standard deviation over 3 seeds unless stated. "Other room" is the half of our benchmark that compares to the paper.

| Measure | Paper | Us | Reading | Source |
|---|---|---|---|---|
| PLDM, good data, other room | 97.8 ± 0.7 | 84.7 ± 3.8 | below | 3.7 (a66f9de) |
| PLDM full, whole benchmark | 98.0 ± 1.5 | 92.3 ± 2.3 | close | 3.5 (25114f6) |
| No variance (α = 0) | 13.4 ± 9.2 | 7.0 ± 3.6 | reproduced | 3.5 |
| No covariance (β = 0) | 29.2 ± 4.4 | 32.7 ± 0.6 | reproduced | 3.5 |
| No smoothness (δ = 0) | 71.0 ± 3.0 | 91.3 ± 1.5 | not reproduced | 3.5 |
| With IDM (ω = 1) | no effect (98.0) | 87.3 ± 2.1 | overlapping intervals | 3.5 |
| Data efficiency, 5k transitions | almost 80 | 72.3 (GCIQL 27.3) | reproduced | 3.6 (8f8d484) |
| Random data | ~78 | 8.7 at 2000 steps, 80 at 30,000 steps | reproduced after long training | 3.6, 3.14 (78ae464) |
| Short trajectories (T = 17), other room | ~86 | 80 (1 seed) | reproduced | 3.7 |
| No trajectory through the door, other room | 34.4 ± 2.7 | 0.7 ± 0.9 | not reproduced | 3.7 |
| New task: flee a pursuer at 1 px / step | PLDM ahead of HILP | 39 against 0 (simple baselines) | reproduced, without HILP | 3.9 (e14c261) |
| Unseen door, N = 1 / N = 10 layouts | PLDM alone generalizes | 22.3 vs 6.0 / 7.7 vs 20.0 (GCIQL) | in part | 3.8 (becf054) |
| GCIQL, other room | 98.0 ± 0.9 | 32.0 ± 5.9 | not reproduced | 3.7 |
| GCBC, other room | 86.0 ± 2.0 | 49 (50 / 56 / 42) | below | 3.13 (e3d1527) |

## Gaps and their explanations

- **Data generator, fixed.** Our first collector let only 9.7 % of trajectories cross the door; it lacked the official `cross_wall_rate` mechanism. Fixed at the source: 33.6 % (paper: around 35 %). The whole baseline was rerun (3.13): PLDM 83 → 95 %, crossing pairs 66 → 90 %, GCBC 53.3 → 70.7 %, GCIQL 53.3 → 62.0 % (3.7, 1e67177; 3.13, e3d1527).
- **Undertrained predictor (3.14).** At 2000 steps the predictor sees about 0.7 % of an epoch (the paper: 10 epochs). On random data it stays on a plateau where it ignores the action (action sensitivity 0.06 at H = 4), and the cosine learning rate dies before it leaves it. Same data and model with the schedule over 30,000 steps: 59 % at 5k, 75 % at 10k, 82 % at 20k, 80 % at 30k, sensitivity 0.97. On 10 door layouts, 6000 steps instead of 2000 bring PLDM to 86 % on seen doors and 38 % on unseen ones, ahead of GCIQL (20 %), one seed (3.8, becf054).
- **Closed room.** With no transition through the door, our predictor never learns that the door can be crossed (0.7 % against 34.4 %), while staying at 100 % within a room. Not tested further.
- **Smoothness and MPPI.** Without the smoothness term we keep 91 %; our encoder seems smooth enough without it (assumed). Our MPPI is shorter and poorer than the official code (H 64 and 500 samples against 96 and 2000), a likely reason for 84.7 against 97.8 % (assumed).

## Extra tests

- **Loss ablation.** Variance prevents collapse (std 8e-4, rank 1.1, 7.0 %). Covariance makes the map plannable: without it the position probe stays perfect (R² 0.9998) but local distance order drops to 0.56 (full: 0.86) and success to 32.7 % (3.5, 25114f6, b33a72a).
- **New task.** Same JEPA, same MPPI, cost flipped toward fleeing: survival 97 / 89 / 59 / 39 % at pursuer speeds 0.25 / 0.5 / 0.75 / 1.0 px per step; straight-line, random and still baselines fall to 5 % at 0.75 and 0 % at 1.0 (3.9, e14c261).
- **Latent map against planner success, 43 models.** Global geodesic order (Spearman +0.60 [0.32 ; 0.80]) and predictor alignment at H = 16 (+0.59 [0.30 ; 0.80]) predict success; the longest H1 bar does not (+0.01 [−0.24 ; 0.28]). Leave-one-out R²: encoder alone 0.56, predictor alone 0.33, both 0.67. On the same random data, near-identical encoders give 9 % or 74 to 82 % depending on the predictor (alignment 0.25 against 0.96) (3.11, 5cce052).

## Conclusion and contribution

Planning in the latent space of a JEPA works, and variance and covariance are indispensable, as in the paper. PLDM is data efficient, stitches short trajectories and transfers to a new task without retraining. Random data is reproduced once the generator is fixed and the predictor trained long enough. Not reproduced: the closed room, the effect of smoothness, the paper's GCIQL, and a clear generalization to unseen doors.

For a study of the topology of JEPA latents, this gives a ground truth: a measure of the latent map counts only if it predicts the robot's success. Here geometry predicts and topology does not (Two-Rooms has no hole, so a long H1 bar is a spurious loop); the predictor must be measured, not only the encoder; and a position probe is not enough (R² ≈ 1 for 37 models out of 43; the no-covariance model has R² 0.9998 and 33 % success).

## Limits

- 3 seeds at the key points, 1 elsewhere (3.6, 3.7, 3.8 at 6000 steps, 3.14). In 3.11, models of one variant are not independent: intervals are optimistic.
- Smaller scale: smaller encoder, 2000 steps instead of 10 epochs, the same loss weights for every dataset, MPPI H = 64 and 500 samples.
- **Our GCIQL is far from the paper's** (32.0 against 98.0 % in the other room): our encoder, OGBench settings (α 0.3), 6000 steps, no tuning. All our comparisons to GCIQL and GCBC favour PLDM; HILP, HIQL and CRL are absent.
- Two-Rooms only; layouts are moved doors, not PointMaze; pursuer speed in px per step, a unit the paper does not give.
