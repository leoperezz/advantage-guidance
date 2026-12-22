"""Collect expert demonstrations or learned-policy rollouts in OCBench Hanoi Triple."""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

from .advantage_guidance import AdvantageGuidance
from .data import Chunks
from .evaluate import make_env, predict_chunk

ENV_NAME = "visual-hanoi-cpu-triple-disk-in-tower-v0"


def collect_episode(env, controller, seed, interval, *, keep_failures=False):
    obs, info = env.reset(seed=seed)
    controller.reset(obs, info)
    sim = env.unwrapped
    frames, actions, rewards, qpos, qvel = [], [], [], [], []

    for step in range(env.spec.max_episode_steps):
        if step % interval == 0:
            frames.append(sim.get_pixel_observation())
        qpos.append(sim.data.qpos.copy())
        qvel.append(sim.data.qvel.copy())
        action = controller.select_action(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        rewards.append(reward)
        if terminated or truncated or controller.done:
            break

    success = bool(info["success"])
    if not keep_failures and not (terminated and success):
        return None, success

    frames.append(sim.get_pixel_observation())
    terminals = np.zeros(len(actions), dtype=bool)
    terminals[-1] = True
    return {
        "observations": np.stack(frames),
        "actions": np.asarray(actions, dtype=np.float32),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "qpos": np.asarray(qpos, dtype=np.float32),
        "qvel": np.asarray(qvel, dtype=np.float32),
        "terminals": terminals,
        "masks": (~terminals).astype(np.float32),
    }, success


class PolicyController:
    done = False

    def __init__(self, sim, agent, cameras, stats, noise_std, rng):
        self.sim = sim
        self.agent = agent
        self.cameras = cameras
        self.stats = stats
        self.noise_std = noise_std
        self.rng = rng
        self.queue = deque()

    def reset(self, obs, info):
        self.queue.clear()

    def select_action(self, rgb, info):
        if not self.queue:
            chunk = predict_chunk(self.agent, self.sim, rgb, self.cameras, self.stats)
            if self.noise_std:
                noise = self.rng.normal(0, self.noise_std, chunk.shape[-1])
                chunk = (chunk + noise).clip(-1, 1)
            self.queue.extend(chunk)
        return self.queue.popleft()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, help="Use this learned policy")
    parser.add_argument(
        "--dataset", type=Path, help="Expert NPZ used by the checkpoint"
    )
    parser.add_argument(
        "--weight", type=float, help="Override checkpoint guidance weight"
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.0,
        help="Exploration noise in environment action units, shared within each chunk",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.checkpoint and args.dataset is None:
        parser.error("--checkpoint needs --dataset")
    if not args.checkpoint and (
        args.dataset or args.weight is not None or args.noise_std
    ):
        parser.error("--dataset, --weight and --noise-std require --checkpoint")
    if args.noise_std < 0 or not np.isfinite(args.noise_std):
        parser.error("--noise-std must be finite and nonnegative")
    cfg = yaml.safe_load(args.config.read_text())
    env_cfg = cfg["env"]
    interval = cfg["train"]["chunk_size"]
    if env_cfg["suite"] != "ocbench" or env_cfg["name"] != ENV_NAME:
        parser.error(f"expected env.name: {ENV_NAME} from OCBench")
    if args.episodes < 1 or interval < 1 or args.seed < 0:
        parser.error("episodes and chunk_size must be positive and seed nonnegative")
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    policy_rollout = args.checkpoint is not None
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = make_env(env_cfg, **({} if policy_rollout else {"ob_type": "states"}))
    episodes = []
    successes = 0
    try:
        if policy_rollout:
            saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            trained = saved["config"]
            if trained["env"] != env_cfg or trained["train"]["chunk_size"] != interval:
                raise ValueError("Checkpoint environment or chunk size mismatch")
            dataset = Chunks(env_cfg, interval, trained["ag"]["discount"], args.dataset)
            if any(
                not torch.equal(v, saved["stats"][k]) for k, v in dataset.stats.items()
            ):
                raise ValueError("Checkpoint normalization mismatch")
            rng = np.random.default_rng(args.seed)
            example = dataset.sample(rng, 1, args.device)
            agent = AdvantageGuidance(
                trained, example, dataset.stats["limit"], args.device
            )
            agent.load_state_dict(saved["agent"])
            agent.eval()
            if args.weight is not None:
                agent.ag["guidance_weight"] = args.weight
            controller = PolicyController(
                env.unwrapped,
                agent,
                env_cfg["cameras"],
                dataset.stats,
                args.noise_std,
                rng,
            )
        else:
            from ocbench.oracles.controllers.hanoi import HanoiController

            controller = HanoiController(env, p_mistake=0)
        for attempt in range(args.episodes if policy_rollout else args.episodes * 10):
            episode, success = collect_episode(
                env,
                controller,
                args.seed + attempt,
                interval,
                keep_failures=policy_rollout,
            )
            if episode is None:
                continue
            episodes.append(episode)
            successes += success
            print(
                f"Collected {len(episodes)}/{args.episodes} (seed {args.seed + attempt}, success={success})",
                flush=True,
            )
            if len(episodes) == args.episodes:
                break
    finally:
        env.close()
    if len(episodes) != args.episodes:
        raise RuntimeError(
            f"Collected only {len(episodes)}/{args.episodes} successful episodes"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.concatenate([ep[key] for ep in episodes]) for key in episodes[0]}
    with args.output.open("xb") as file:
        np.savez_compressed(file, observation_interval=interval, **arrays)
    print(f"Saved {args.output} ({successes}/{len(episodes)} successes)")


if __name__ == "__main__":
    main()
