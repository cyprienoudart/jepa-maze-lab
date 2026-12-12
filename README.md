# jepa-maze-lab

> **This repository is an independent re-work / reproduction of PLDM (Sobal et al.).** It is not affiliated with the authors of the paper. The final deck, a text summary of it and the paper itself (CC BY 4.0) are in [`presentation/`](presentation/).
>
> - Vlad Sobal, Wancong Zhang, Kyunghyun Cho, Randall Balestriero, Tim G. J. Rudner, Yann LeCun. *Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models*. arXiv:2502.14819, 2025. <https://arxiv.org/abs/2502.14819>

A small, from-scratch reproduction of **PLDM** (Planning with Latent Dynamics Models): learn an action-conditioned JEPA world model from reward-free offline trajectories, then plan in its latent space to reach goals in a maze.

## Paper

Vlad Sobal, Wancong Zhang, Kyunghyun Cho, Randall Balestriero, Tim G. J. Rudner, Yann LeCun. *Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models.* NeurIPS 2025. [arXiv:2502.14819](https://arxiv.org/abs/2502.14819) · [official code](https://github.com/vladisai/PLDM) · [project page](https://latent-planning.github.io).

## What this repository reproduces

- **Environment**: Two-Rooms, a point mass seen from above in a 64x64 image with two channels (agent, walls), rewritten from scratch, with an offline dataset of random trajectories.
- **World model**: a convolutional encoder and an action-conditioned predictor unrolled over several steps. Loss: latent prediction, VICReg variance and covariance terms, temporal smoothness, and an inverse dynamics model.
- **Planner**: MPPI in the latent space, minimising the latent distance to the goal, replanned at every step.
- **Evaluation**: success rate on held-out start and goal pairs.

Everything is sized to train in a few minutes on a laptop CPU or Apple MPS.

## Setup

Requires [uv](https://docs.astral.sh/uv/). The Python version is pinned in `.python-version`.

```bash
uv sync                                   # create .venv with the locked dependencies
uv run pytest -q                          # run the tests
export JEPA_MAZE_LAB_DATA=~/data/jepa-maze-lab   # datasets, checkpoints and figures live here, outside git
```

## Planned commands

These land with the tasks that build them:

```bash
uv run python scripts/make_dataset.py     # generate offline Two-Rooms trajectories
uv run python scripts/train.py            # train the JEPA world model
uv run python scripts/plan.py             # run MPPI planning and report the success rate
```

## How work is organised

Each task has its own branch, worktree and pull request into `main`. `main` is protected: squash merge only, and the `checks` job (`tools/ci/checks.sh`) must pass. Tasks are tracked outside the repository; commits and pull requests reference them by their id.

## License

Not yet chosen.
