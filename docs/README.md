# Advantage Guidance documentation

Run commands from the repository root. Choose a workflow based on your input data.

| Goal | Start here | Entry point |
| --- | --- | --- |
| Find a task, its goal and available RGB data | [Environment catalog](environments.md) | 26 paper tasks plus 2 Hanoi variants |
| Train ACT or SmolVLA on RGB, text and proprioception | [PyTorch guide](policies.md) | `policies/train.py` |
| Run ACT or SmolVLA on a remote GPU and track metrics | [Modal and W&B](policies.md#modal-gpu-training) | `configs/act.yaml` or `configs/smolvla.yaml` |
| Run the original state-based experiments and baselines | [JAX guide](paper.md) | `main.py` |

The [paper](https://arxiv.org/pdf/2610.19783) reports the state-based experiments. The LeRobot policies are extensions. Use separate Python environments and checkpoint directories for the two workflows.

## First run on OCBench

```bash
./install.sh
export MUJOCO_GL=egl
policies/.venv/bin/python -m policies.train policies/act/config.yaml --smoke --rollout
```

Look for nonzero gradient norms and `Guided actions (1, 25, 7)`. The final line reports whether this short rollout succeeded. A single update is useful for checking the pipeline. Measure task performance after training with full episodes and multiple seeds.
