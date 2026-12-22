# Original JAX experiments

[Documentation](README.md) · [Environment catalog](environments.md) · [Visual policies](policies.md)

Run these commands from the repository root. The original [Advantage Guidance agent](../agents/advantage_guidance.py) uses the [JAX dependencies](../original/pyproject.toml) in `original/.venv`. The root environment is for PyTorch and Modal.

## Install and run a short check

```bash
./install-paper.sh
source original/.venv/bin/activate
export MUJOCO_GL=egl
original/.venv/bin/python scripts/exp_advantage_guidance.py --suite all --debug --local
bash sbatch/advantage_guidance_ogbench_debug_local.sh
bash sbatch/advantage_guidance_ocbench_debug_local.sh
```

The generator writes two scripts. Each runs ten updates on the first task of its suite with one evaluation episode. These runs still download the benchmark data. The OCBench launcher uses MJWarp and requires a compatible GPU. Debug mode disables W&B logging. For regular single runs, pass `--wandb_offline=True` for local tracking or sign in to W&B for online logging.

## Run a specific task

For an individual OGBench run, replace `--env_name` with a JAX ID from the [catalog](environments.md). Keep the agent file flag before the field overrides.

```bash
MUJOCO_GL=egl original/.venv/bin/python main.py \
  --agent=agents/advantage_guidance.py \
  --env_name=puzzle-3x3-play-singletask-task1-v0 --seed=0 \
  --agent.action_chunking=True --agent.horizon_length=5 \
  --agent.num_imagined_actions=7 --agent.adv_gaussian_std=0.1 \
  --agent.residual_parameterization=True --agent.expectile=0.9 \
  --guidance_weights=0,0.75,1,1.25,1.5,2,2.5,4 \
  --sparse=True --offline_steps=500000 --eval_interval=50000 \
  --eval_episodes=30 --eval_vecenv_size=10 --save_interval=100000 \
  --wandb_offline=True
```

For OCBench, generate the complete commands to include the correct network widths, shard counts and training duration. This example extracts the Block Double T2 command for seed 1. Inspect it before running the last line.

```bash
original/.venv/bin/python scripts/exp_advantage_guidance.py --suite ocbench --local
grep -F -- '--env_name=block-lite-double-task2-v0 ' sbatch/advantage_guidance_ocbench_local.sh \
  | grep -F -- '--seed=1 ' > sbatch/one_ocbench_run.sh
cat sbatch/one_ocbench_run.sh
bash sbatch/one_ocbench_run.sh
```

The generated commands use online W&B by default. Append `--wandb_offline=True` to the command in the extracted file for offline logging. The same selection procedure works for OGBench with `--suite ogbench`, the matching filename and a valid task ID and seed.

## Sweep settings

| Setting | OGBench | OCBench lite |
| --- | --- | --- |
| Tasks × seeds | 20 × 10, seeds 0–9 | 6 × 10, seeds 1–10 |
| Updates | 500,000 | 100,000 for Block Single, 1,000,000 otherwise |
| Batch size / action horizon | 256 / 5 | 1,024 / 3 |
| Expectile / discount | 0.9 / 0.99 | 0.5 / 0.999 |
| Evaluation | 30 episodes every 50,000 steps | 500 episodes every 100,000 steps |
| Save interval | 100,000 | 250,000 |
| Rewards | Sparse −1/0 | Native 0/1 |
| Guidance weights | 0, 0.75, 1, 1.25, 1.5, 2, 2.5, 4 | 0, 0.5, 1, 1.5, 2, 3, 4 |

See [shared settings](../scripts/_common.py) and [AG overrides](../scripts/exp_advantage_guidance.py). The trainer writes `flags.json`, `train.csv`, `eval.csv` and `params_<step>.pkl` under `exp/<wandb_project>/<wandb_run_group>/<run_name>/`. Each guidance weight has its own evaluation results. To evaluate a saved agent, repeat its original command with the same architecture and add `--eval_only=True --restore_path=/path/to/run_directory --restore_epoch=100000`. Select a step that exists in that directory.

## Launch a sweep

```bash
original/.venv/bin/python scripts/exp_advantage_guidance.py --suite all
```

This generates SLURM wrappers for 200 OGBench and 60 OCBench runs. Review the resources and log directory first. The following commands submit the arrays and require SLURM and GNU parallel.

```bash
bash sbatch/advantage_guidance_ogbench.sh
bash sbatch/advantage_guidance_ocbench.sh
```

Use `--local` during generation for sequential scripts with the suffix `_local.sh`. To generate baseline commands, replace `advantage_guidance` in the generator filename with `edp`, `fql`, `qgf`, `cfgrl`, `fawr`, `rcp_a`, `rcp_r` or `crr`.
