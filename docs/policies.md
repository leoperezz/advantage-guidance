# PyTorch Advantage Guidance with LeRobot

[Documentation](README.md) · [Environment catalog](environments.md) · [Original JAX experiments](paper.md)

## Install and check both policies

Run these commands from the repository root. The installer creates `.venv` with Python 3.12 using [the root dependencies](../pyproject.toml), including Modal, and the root lockfile. This preserves the original Gymnasium and NumPy versions for JAX. If uv is missing, the installer bootstraps it with Python 3 and venv. Model weights and data download on first use.

```bash
./install.sh
export MUJOCO_GL=egl  # headless Linux with EGL
.venv/bin/python -m policies.train configs/act.yaml --smoke --rollout
.venv/bin/python -m policies.train configs/smolvla.yaml --smoke --rollout
```

Each smoke test takes one optimizer step on real data, checks the actor, Q and value gradients, and samples guided actions. `--rollout` also executes up to one action chunk in MuJoCo. This only checks the pipeline. For a full run, omit `--smoke`. During training, `--rollout` evaluates one episode at each checkpoint. Use `--device cpu` to override CUDA, or reduce `batch_size` and the camera count if GPU memory is limited.

## Train and resume

Choose either command. The default YAML files run 30,000 updates and save every 5,000 steps.

```bash
.venv/bin/python -m policies.train configs/act.yaml --output exp/act
.venv/bin/python -m policies.train configs/smolvla.yaml --output exp/smolvla
```

To continue an interrupted run, select an existing checkpoint and keep the same policy, task, data, chunk size and AG settings. Set `train.steps` to the desired total step count. The checkpoint includes the optimizer, normalization statistics, target critics and random generator states.

```bash
.venv/bin/python -m policies.train configs/smolvla.yaml --output exp/smolvla --resume exp/smolvla/step_5000.pt
```

Without `--output`, checkpoints go to `exp/torch/<run_name>/step_<step>.pt`. Use a fresh output directory for each seed to prevent overwriting checkpoints. Losses and gradient norms print on the first update and every 100 steps. Run `.venv/bin/python -m policies.train --help` for all options.

Use `--resume latest` to select the highest numbered checkpoint in the output directory. Each save writes a temporary file and renames it after the write completes. A new run refuses to overwrite existing checkpoints. By default the run name combines the model, environment ID and seed. Set `run_name` explicitly when comparing hyperparameters for the same seed.

## Hanoi Triple without autoreset

See [the ACT training diagram and guidance comparison](act_advantage.md) for the residual AdaLN experiment and [the commands to fine-tune on policy rollouts](act_advantage.md#continuar-con-experiencia-de-la-política).

Use [ACT](../configs/act_hanoi.yaml) or [SmolVLA](../configs/smolvla_hanoi.yaml) for `visual-hanoi-cpu-triple-disk-in-tower-v0`. The episode succeeds when the three disks are stacked on the center peg. OCBench has no published RGB shard for this task, so first collect a local NPZ with the scripted controller. Run these commands from the repository root after installation.

```bash
export MUJOCO_GL=egl
.venv/bin/python -m policies.collect_hanoi configs/act_hanoi.yaml --episodes 20 --output data/hanoi-triple.npz
.venv/bin/python -m policies.train configs/act_hanoi.yaml --dataset data/hanoi-triple.npz --rollout
```

To train SmolVLA on the same demonstrations, replace `configs/act_hanoi.yaml` with `configs/smolvla_hanoi.yaml` in the training command. Use `--episodes 2` when collecting and add `--smoke` when training for a quick pipeline check. The collector records all three cameras every 25 steps with the supplied configs. The training chunk size must be a multiple of the interval used to collect the data.

For a Modal run, upload the generated shard to the volume named in the config, then pass its mounted path to the launcher.

```bash
.venv/bin/modal volume put advantage-guidance data/hanoi-triple.npz /data/hanoi-triple.npz
.venv/bin/python -m policies.launch_modal configs/act_hanoi.yaml --dataset /runs/data/hanoi-triple.npz --detach --rollout
```

## Modal GPU training

Use [configs/act.yaml](../configs/act.yaml) or [configs/smolvla.yaml](../configs/smolvla.yaml) for local and remote runs. After `./install.sh`, check the job definition locally, then [authenticate Modal](https://modal.com/docs/sdk/py/latest/config) once on the launching machine.

```bash
source .venv/bin/activate
python -m policies.launch_modal configs/act.yaml --dry-run
modal setup
```

Alternatively, copy [.env.example](../.env.example) to `.env` in the repository root and set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`. Both Python launchers read this file without overriding exported variables. The standalone Modal CLI uses its own profile or exported variables. Keep credentials out of YAML, which is stored in checkpoints and logged to W&B.

The following commands use paid GPU time. Start with a single update. Use either full training command when ready.

```bash
python -m policies.launch_modal configs/act.yaml --smoke
python -m policies.launch_modal configs/act.yaml --detach
python -m policies.launch_modal configs/smolvla.yaml --detach --rollout
```

Without `--detach`, the launcher streams logs and waits for completion. With [detached execution](https://modal.com/docs/guide/apps), monitor the job in the Modal dashboard. The [image](https://modal.com/docs/sdk/py/latest/Image) uses the frozen root lockfile and Python 3.12. Only policy Python sources and the selected configuration accompany the dependencies. Remote training downloads the configured dataset by default. Use `--dataset` with an NPZ already uploaded to the volume mounted at `/runs`.

| YAML field | Effect |
| --- | --- |
| `modal.gpu`, `cpu`, `memory_mb` | One L4, 4 CPU cores and 32,768 MB of host memory by default |
| `modal.timeout_seconds` | Maximum runtime per invocation, 86,400 seconds by default |
| `modal.volume` | Named [Volume](https://modal.com/docs/guide/volumes) mounted at `/runs` for checkpoints and caches |
| `modal.resume` | When true, start from the latest checkpoint if present. When false, require a fresh directory. Smoke tests always start fresh on Modal. |
| `train.save_every` | Save and commit every N updates and at the final update. All numbered checkpoints are kept. |

To continue after a timeout, rerun the same command. Keep the same volume and run name. Increase `train.steps` to extend a finished run. Avoid simultaneous writers to the same run directory. To list or download checkpoints with the default ACT configuration, run these commands from an authenticated shell.

```bash
modal volume ls advantage-guidance /checkpoints/act-visual-block-single-task1-v0-seed42
modal volume get advantage-guidance /checkpoints/act-visual-block-single-task1-v0-seed42/step_5000.pt .
```

## Weights & Biases

Set `wandb.enabled: true` in the selected YAML and choose `wandb.project` and optionally `wandb.entity`. Set `WANDB_API_KEY` in the local environment or root `.env`. The launcher passes only this key as a [Modal Secret](https://modal.com/docs/guide/secrets). Alternatively, set `modal.wandb_secret` to an existing dedicated Modal Secret containing `WANDB_API_KEY`. This takes precedence over the local key. The launcher does not send the local `.env` file.

The trainer logs `train/bc`, `train/conditional`, critic and value losses, and three gradient norms on the first update, every `train.log_every` updates and each checkpoint. With `--rollout`, look for `eval/success_rate` and `eval/episodes`. Charts use the optimizer update as their [horizontal axis](https://docs.wandb.ai/models/track/log/customize-logging-axes). Checkpoints contain the [W&B run ID](https://docs.coreweave.com/products/wandb/runs/resuming) to continue the same online run. Keep the project and entity unchanged when resuming.

For a local check without uploading metrics, enable W&B in YAML and run `WANDB_MODE=offline python -m policies.train configs/act.yaml --smoke`.

## Data and configuration

Edit [ACT](../configs/act.yaml) or [SmolVLA](../configs/smolvla.yaml). Each run uses one task and one instruction supplied in YAML. Use an instruction that describes the selected goal. Learning to distinguish multiple instructions requires varied training data. The actors see RGB and the first 14 positions and velocities of the UR5e and gripper. The offline critics and value network can also see object state and available button states.

- **OCBench** defaults to the first training shard of `visual-block-single-task1-v0`. Cameras 0, 1 and 2 are front, side and wrist. The visual release also includes `visual-block-double-task1-v0` and `visual-chamber-easy-task2-v0`. These use different control settings from the paper's lite tasks. Set `chunk_size` to a multiple of the RGB observation interval (25 for the default). The loader pairs each image with its joint state, masks padded actions and stops returns at episode boundaries. It uses the 1st and 99th action percentiles and preserves the gripper range.
- **OGBench** supports visual single-task manipulation. Replace the YAML `env` section with the example below and set `train.chunk_size` to 5. The full visual dataset expands to more than 12 GB in RAM. Rewards are relabelled for the chosen goal and converted to sparse rewards.

```yaml
env:
  suite: ogbench
  name: visual-cube-single-play-singletask-task1-v0
  instruction: Move the cube to x = 0.425 m and y = -0.10 m.
  cameras: [0]
```

Pass `--dataset /path/to/train.npz` to use a local shard matching the selected environment. Keep the original benchmark fields, including `qpos` and `qvel`. For offline alignment tests without downloads, run `.venv/bin/python -m unittest policies.test_data`.

## How the actors use Advantage Guidance

The [PyTorch implementation](../policies/advantage_guidance.py) trains twin IQL critics, moving targets and an expectile value network. For each state it scores the recorded action chunk and K imagined chunks, standardizes their advantages within that group and adds Gaussian noise to the labels. SmolVLA and ACT in `concat` mode share parameters across losses and append the advantage and a presence flag to the state. The Hanoi ACT preset uses `ag.conditioning: adaln_residual` to train a separate correction on detached decoder features. Omitting the setting keeps the original ACT adapter.

- [SmolVLA](../policies/smolvla/actor.py) loads [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base) with its tokenizer and flow-matching loss. The full checkpoint supplies the vision-language weights, so `load_vlm_weights: false` skips a redundant backbone download. At every Euler step the sampler combines the unconditional velocity with the weighted difference between positive and negative velocities.
- [ACT](../policies/act/actor.py) uses a trainable UTF-8 byte embedding and GRU for the instruction, passed as an extra transformer token. It retains the native CVAE reconstruction and KL losses. ACT predicts actions directly, so this experimental variant applies the same contrast to the output chunks. Use K = 1 because standard ACT inference uses a fixed zero latent.


## Tuning and troubleshooting

| Setting or symptom | What to do |
| --- | --- |
| Switch tasks | Copy a policy YAML, edit the entire `env` section using the [catalog](environments.md), adjust `train.chunk_size` and pass the copy to the trainer. |
| Control learning rates | Set `train.actor_lr`, `train.critic_lr` and `train.value_lr` independently. `train.grad_clip` limits each module’s gradient norm. |
| Adjust the critic | `ag.discount` applies per control step. `ag.expectile` controls the value loss and `ag.tau` sets the target update fraction. |
| Compare guided and unconditional sampling | Use `ag.guidance_weight: 0.0` for unconditional inference. Positive weights scale the contrast between `cg_positive_adv` and `cg_negative_adv`. |
| GPU memory runs out | Start with `train.batch_size: 1` and `cameras: [0]`. For SmolVLA, try `ag.num_imagined_actions: 1`. The conditional batch has B × (K + 1) examples. |
| RGB data or joint arrays missing | Use a visual dataset with `observations`, `actions`, `terminals`, `qpos` and `qvel`. OCBench also needs `observation_interval`, `rewards` and `masks`. Keep `button_states` for OGBench Scene and Puzzle. |
| Rendering fails on a headless host | Set `MUJOCO_GL=egl` before starting Python on a host with working EGL. OCBench offline training can run without rendering when `--rollout` is omitted. OGBench uses a simulator reset to relabel tasks. |
