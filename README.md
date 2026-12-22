
<div align="center">

<div id="user-content-toc" style="margin-bottom: 50px">
  <ul align="center" style="list-style: none;">
    <summary>
      <h1>Reinforcement Learning via Advantage Guidance</h1>
      <br>
      <h2><a href="https://arxiv.org/abs/2610.19783" style="color: #73A4C6">[Paper]</a> &emsp; <a href="https://advantage-guidance.github.io/" style="color: #73A4C6">[Website]</a></h2>
    </summary>
  </ul>
</div>

</div>

![Advantage Guidance overview and benchmark results](assets/teaser.svg)

## Overview

Advantage Guidance (AG) an off-policy RL algorithm that trains with a **simple supervised learning loss** conditioned on advantages, yet **outperforms** strong RL methods. The key is to make the policy genuinely responsive to advantage conditioning, then use contrastive diffusion guidance at sampling time for advantage maximization.

This repository contains AG and the baselines used in our OGBench and OCBench comparison. The implementation is in [`agents/advantage_guidance.py`](agents/advantage_guidance.py).

## Installation

Run from the repository root. Both installers use Python 3.12 and separate uv lockfiles. If uv is missing, the installer uses Python 3 with venv to bootstrap it. Git is required for OCBench.

| Workflow | Installer | Python interpreter | Dependencies |
| --- | --- | --- | --- |
| Research with PyTorch, LeRobot and Modal (default) | `./install.sh` | `.venv/bin/python` | [pyproject.toml](pyproject.toml) |
| Original JAX experiments | `./install-paper.sh` | `original/.venv/bin/python` | [original/pyproject.toml](original/pyproject.toml) |

If upgrading, the root installer replaces the previous JAX dependencies in `.venv`. Run `./install-paper.sh` to keep running the paper experiments. Select `.venv/bin/python` in your IDE for research. The old `policies/.venv` is no longer used.

```bash
./install.sh
source .venv/bin/activate
modal --version
python -m policies.launch_modal configs/smolvla.yaml --dry-run
```

The installer checks ACT locally. Both dry runs work without credentials. To run one training step on a remote GPU, authenticate once and launch a smoke test. This uses your Modal account and may incur charges.

```bash
modal setup
python -m policies.launch_modal configs/act.yaml --smoke
```

## PyTorch Advantage Guidance with LeRobot

See the [documentation index](docs/README.md), [all 26 paper tasks and their RGB counterparts](docs/environments.md), [PyTorch training guide](docs/policies.md) and [original JAX commands](docs/paper.md).

Use the same [YAML configs](configs/) for [Modal GPU training, persistent checkpoints and W&B tracking](docs/policies.md#modal-gpu-training).

The [ACT](policies/act/) and [SmolVLA](policies/smolvla/) implementations share the [PyTorch Advantage Guidance algorithm](policies/advantage_guidance.py). Training presets live in [configs/](configs/). For the three-disk stacking task, see the [Hanoi Triple data collection and training commands](docs/policies.md#hanoi-triple-without-autoreset).

```bash
export MUJOCO_GL=egl
.venv/bin/python -m policies.train configs/act.yaml --smoke --rollout
.venv/bin/python -m policies.train configs/smolvla.yaml --smoke --rollout
```

## Environments and Datasets

The paper experiments use simulated environments from [OGBench](https://github.com/seohongpark/ogbench) and [OCBench](https://github.com/seohongpark/ocbench). There are also other environment types supported under `envs/`, such as exorl, d4rl, and robomimic, though they are not used in the paper.

### OGBench

The paper uses `cube-single`, `cube-double`, `scene`, and `puzzle-3x3`, with tasks 1–5 for each family. The default 1M datasets will be automatically downloaded to `~/.ogbench/data`. Sparse rewards are enabled by default. There is no need to set `--ogbench_dataset_dir`, which is only used for local sharded datasets (e.g. the 100M datasets).

### OCBench

The paper uses lite environments `block-single`, `block-double`, and `chamber-easy`. Training automatically downloads datasets to `$XDG_CACHE_HOME/ocbench/datasets`, or `~/.cache/ocbench/datasets` when unset. Each shard contains 10k trajectories. Our experiments set `--sparse=False` to retain OCBench's original sparse 0/1 rewards.

## Running a single experiment

Run `./install-paper.sh` and `source original/.venv/bin/activate` first. The original JAX experiments are launched through `main.py`. The agent configuration is passed via `--agent=agents/<agent>.py` and all agent hyperparameters can be overridden with `--agent.<key>=<value>`.

### Advantage Guidance (our method)

For example, run AG on OGBench Puzzle 3×3 T1:

```bash
MUJOCO_GL=egl original/.venv/bin/python main.py \
  --agent=agents/advantage_guidance.py \
  --agent.num_imagined_actions=7 \
  --agent.residual_parameterization=True \
  --agent.adv_gaussian_std=0.1 \
  --guidance_weights=0,0.75,1,1.25,1.5,2,2.5,4 \
  --agent.action_chunking=True \
  --agent.horizon_length=5 \
  --env_name=puzzle-3x3-play-singletask-task1-v0 \
  --offline_steps=500000 \
  --eval_episodes=30 \
  --eval_vecenv_size=10
```

The `--env_name` values used in the paper are `cube-single-play-singletask-task<1-5>-v0`, `cube-double-play-singletask-task<1-5>-v0`, `scene-play-singletask-task<1-5>-v0`, `puzzle-3x3-play-singletask-task<1-5>-v0`, `block-lite-single-task1-v0`, `block-lite-double-task<1-2>-v0`, and `chamber-lite-easy-task<1-3>-v0`. The `--guidance_weights` flag evaluates every listed weight at each evaluation interval and logs a separate success rate for each. Checkpoints are saved to  `exp/advantage-guidance/<wandb_run_group>/<run_name>/params_<step>.pkl`, alongside CSV logs.

## Launching full paper experiments (via SLURM)

Each `scripts/exp_*.py` writes a submission wrapper to `sbatch/`. Run the wrapper with `bash` to submit its SLURM array. The workers use [GNU parallel](https://www.gnu.org/software/parallel/), so install it on your cluster. Run these commands from the repository root with the environment installed above.

### Advantage Guidance

```bash

# OGBench
python scripts/exp_advantage_guidance.py --suite ogbench && bash sbatch/advantage_guidance_ogbench.sh

# OCBench
python scripts/exp_advantage_guidance.py --suite ocbench && bash sbatch/advantage_guidance_ocbench.sh
```

### Baselines

```bash
python scripts/exp_edp.py --suite ogbench && bash sbatch/edp_ogbench.sh
python scripts/exp_fql.py --suite ogbench && bash sbatch/fql_ogbench.sh
python scripts/exp_qgf.py --suite ogbench && bash sbatch/qgf_ogbench.sh
python scripts/exp_cfgrl.py --suite ogbench && bash sbatch/cfgrl_ogbench.sh
python scripts/exp_fawr.py --suite ogbench && bash sbatch/fawr_ogbench.sh
python scripts/exp_rcp_a.py --suite ogbench && bash sbatch/rcp_a_ogbench.sh
python scripts/exp_rcp_r.py --suite ogbench && bash sbatch/rcp_r_ogbench.sh
python scripts/exp_crr.py --suite ogbench && bash sbatch/crr_ogbench.sh
```

For OCBench, replace `--suite ogbench` with `--suite ocbench` and `_ogbench.sh` with
`_ocbench.sh`.

## Acknowledgments

This codebase builds on [Q-Guided Flow (QGF)](https://github.com/zhouzypaul/qgf),

## BibTeX

```bibtex
@article{zhou2026reinforcement,
  title   = {Reinforcement Learning via Advantage Guidance},
  author  = {Zhou, Zhiyuan and Levine, Sergey},
  journal = {arXiv preprint arXiv:2610.19783},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.19783}
}
```
