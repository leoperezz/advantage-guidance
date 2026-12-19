# Environment catalog

[Documentation](README.md) · [JAX commands](paper.md) · [PyTorch commands](policies.md)

The [paper, Figure 4 and experimental setup](https://arxiv.org/pdf/2610.19783#page=8) covers **26 tasks across seven families**. The JAX column follows [the sweep definitions](../scripts/_common.py). Copy that ID into `--env_name`. For ACT or SmolVLA, copy the RGB column into `env.name` and set the instruction to describe the goal. Each YAML run trains on one task.

## OGBench

Use `env.suite: ogbench`, `env.cameras: [0]` and `train.chunk_size: 5` for visual manipulation. Each family shares one play dataset across its five tasks. OGBench relabels the rewards for the selected task. The default dataset has about one million transitions and downloads into `~/.ogbench/data`. The [dataset directory](https://rail.eecs.berkeley.edu/datasets/ogbench/) lists separate state and visual archives. Allow over 12 GB of RAM for the uncompressed RGB array alone.

### Cube Single

Coordinates give the target (x, y) in meters.

| Goal | JAX dataset ID | RGB dataset ID |
| --- | --- | --- |
| Move to (0.425, −0.10) | `cube-single-play-singletask-task1-v0` | `visual-cube-single-play-singletask-task1-v0` |
| Move to (0.50, 0) | `cube-single-play-singletask-task2-v0` | `visual-cube-single-play-singletask-task2-v0` |
| Move to (0.35, 0) | `cube-single-play-singletask-task3-v0` | `visual-cube-single-play-singletask-task3-v0` |
| Move diagonally to (0.50, 0.20) | `cube-single-play-singletask-task4-v0` | `visual-cube-single-play-singletask-task4-v0` |
| Move diagonally to (0.50, −0.20) | `cube-single-play-singletask-task5-v0` | `visual-cube-single-play-singletask-task5-v0` |

### Cube Double

| Goal | JAX dataset ID | RGB dataset ID |
| --- | --- | --- |
| Move one cube | `cube-double-play-singletask-task1-v0` | `visual-cube-double-play-singletask-task1-v0` |
| Move both cubes, layout 1 | `cube-double-play-singletask-task2-v0` | `visual-cube-double-play-singletask-task2-v0` |
| Move both cubes, layout 2 | `cube-double-play-singletask-task3-v0` | `visual-cube-double-play-singletask-task3-v0` |
| Swap the two cubes | `cube-double-play-singletask-task4-v0` | `visual-cube-double-play-singletask-task4-v0` |
| Stack the cubes | `cube-double-play-singletask-task5-v0` | `visual-cube-double-play-singletask-task5-v0` |

### Scene

| Goal | JAX dataset ID | RGB dataset ID |
| --- | --- | --- |
| Open the drawer and window | `scene-play-singletask-task1-v0` | `visual-scene-play-singletask-task1-v0` |
| Unlock and lock | `scene-play-singletask-task2-v0` | `visual-scene-play-singletask-task2-v0` |
| Rearrange the scene, medium | `scene-play-singletask-task3-v0` | `visual-scene-play-singletask-task3-v0` |
| Put the cube in the drawer | `scene-play-singletask-task4-v0` | `visual-scene-play-singletask-task4-v0` |
| Rearrange the scene, hard | `scene-play-singletask-task5-v0` | `visual-scene-play-singletask-task5-v0` |

### Puzzle 3×3

Each group of three digits gives one row of the target button states, in simulator order.

| Goal | JAX dataset ID | RGB dataset ID |
| --- | --- | --- |
| Target `110 / 101 / 011` | `puzzle-3x3-play-singletask-task1-v0` | `visual-puzzle-3x3-play-singletask-task1-v0` |
| Target `011 / 111 / 111` | `puzzle-3x3-play-singletask-task2-v0` | `visual-puzzle-3x3-play-singletask-task2-v0` |
| Target `101 / 010 / 101` | `puzzle-3x3-play-singletask-task3-v0` | `visual-puzzle-3x3-play-singletask-task3-v0` |
| Target `111 / 111 / 111` | `puzzle-3x3-play-singletask-task4-v0` | `visual-puzzle-3x3-play-singletask-task4-v0` |
| Target `101 / 101 / 101` | `puzzle-3x3-play-singletask-task5-v0` | `visual-puzzle-3x3-play-singletask-task5-v0` |

## OCBench

The paper uses the lite control settings. Each lite shard contains 10,000 trajectories. The original launcher uses the shard counts below and keeps OCBench’s 0/1 rewards with `--sparse=False`. Files download to `$XDG_CACHE_HOME/ocbench/datasets`, defaulting to `~/.cache/ocbench/datasets`.

The [release manifest used by the OCBench fork](https://huggingface.co/datasets/seohongpark/ocbench/blob/fd771640f7a47879d8b06657fe05389641b5bff9/manifest.jsonl) supplies three corresponding visual tasks with different control settings. Each first visual training shard contains 100 trajectories. The visual loader reads one shard per run. Adding `visual-` to a lite ID will not select a released RGB dataset.

| Goal | JAX lite ID | Lite shards | Released RGB counterpart |
| --- | --- | ---: | --- |
| Move the block to the center | `block-lite-single-task1-v0` | 1 | `visual-block-single-task1-v0` |
| Place both blocks at their targets | `block-lite-double-task1-v0` | 3 | `visual-block-double-task1-v0` |
| Stack the blocks anywhere | `block-lite-double-task2-v0` | 3 | Unavailable |
| Open the drawer and window | `chamber-lite-easy-task1-v0` | 1 | Unavailable |
| Put the block in the drawer | `chamber-lite-easy-task2-v0` | 1 | `visual-chamber-easy-task2-v0` |
| Take the blocks out and stack them | `chamber-lite-easy-task3-v0` | 1 | Unavailable |

For the three RGB tasks, set `env.suite: ocbench`, `env.cameras: [0, 1, 2]` (front, side, wrist) and `train.chunk_size: 25`. Each RGB frame corresponds to 25 control steps. The loader accepts positive multiples of this interval and masks the final partial chunk. A local NPZ must match the selected environment and contain synchronized joint trajectories.

The same release contains `visual-hanoi-single-task1-v0` outside the paper comparison. The repository also includes helpers for D4RL, ExORL and Robomimic. The visual trainer targets OGBench and OCBench manipulation.

### Hanoi Triple — Disk in Tower

The [OCBench fork](https://github.com/leoperezz/ocbench/tree/7b9fdbc9edba64b3ac8408293004431c86ff8648) adds two tasks outside the paper comparison. The arm stacks three disks on the center peg, largest first and smallest last. In the autoreset variant, the same arm then returns the disks to a different random arrangement on the floor.

| Task | GPU ID (MJWarp) | CPU ID | Step limit |
| --- | --- | --- | ---: |
| Stack only | `hanoi-triple-disk-in-tower-v0` | `hanoi-cpu-triple-disk-in-tower-v0` | 7,000 |
| Stack and physically reset | `hanoi-triple-disk-in-tower-autoreset-v0` | `hanoi-cpu-triple-disk-in-tower-autoreset-v0` | 14,000 |

Use either CPU ID with `ocbench.make` in both Python environments. For GPU simulation, use the root JAX environment and pass `nworld` to choose the number of parallel worlds.

```python
import ocbench

env = ocbench.make("hanoi-cpu-triple-disk-in-tower-autoreset-v0")
env.reset(seed=0)
env.step(env.action_space.sample())
env.close()
```

These are simulator IDs. The release manifest has no matching RGB datasets for the visual trainer. The fork includes [instructions for generating LeRobot demonstrations](https://github.com/leoperezz/ocbench/blob/7b9fdbc9edba64b3ac8408293004431c86ff8648/scripts/README.md).
