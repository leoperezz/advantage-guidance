"""Visual manipulation datasets. Frame and control clocks are different in OCBench."""

import numpy as np
import torch


def load_dataset(env, path=None):
    name = env["name"]
    if not name.startswith("visual-"):
        raise ValueError("A visual-* dataset is required for RGB training")
    if env["suite"] == "ocbench":
        import ocbench

        ocbench.parse_env_spec(name)
        if path is None:
            path = ocbench.download_datasets(name, num_shards=1)[0][0]
        # ocbench.load_dataset discards the joint trajectories.
        with np.load(path) as archive:
            data = {
                key: archive[key]
                for key in (
                    "observations",
                    "observation_interval",
                    "terminals",
                    "masks",
                    "actions",
                    "rewards",
                    "qpos",
                    "qvel",
                )
            }
        starts, frames = ocbench.get_episode_offsets(data)
        interval = int(data["observation_interval"])
        steps = np.concatenate(
            [np.arange(a, b, interval) for a, b in zip(starts, starts[1:])]
        )
        images = np.concatenate(
            [np.arange(a, b - 1) for a, b in zip(frames, frames[1:])]
        )
        ends = np.repeat(starts[1:], np.diff(frames) - 1)
    elif env["suite"] == "ogbench" and "-singletask-" in name:
        from pathlib import Path

        import ogbench
        from ogbench.relabel_utils import relabel_dataset
        from ogbench.utils import DEFAULT_DATASET_DIR

        if path is None:
            dataset_name = name.split("-singletask-")[0] + "-" + name.split("-")[-1]
            ogbench.download_datasets([dataset_name])
            path = Path(DEFAULT_DATASET_DIR).expanduser() / f"{dataset_name}.npz"
        data = ogbench.load_dataset(
            path, ob_dtype=np.uint8, compact_dataset=True, add_info=True
        )
        sim = ogbench.make_env_and_datasets(name, env_only=True)
        try:
            relabel_dataset(name, sim, data)
        finally:
            sim.close()
        steps = images = np.flatnonzero(data["valids"])
        boundaries = np.flatnonzero(~data["valids"].astype(bool))
        ends = boundaries[np.searchsorted(boundaries, steps)]
        data["observations"] = data["observations"][:, None]
        data["rewards"] = data["rewards"].clip(-1, 0)
        interval = 1
    else:
        raise ValueError("Expected ocbench or ogbench visual single-task manipulation")
    return data, steps, images, ends, interval


class Chunks:
    def __init__(self, env, horizon, discount, path=None, *, stats=None):
        data, steps, images, ends, interval = load_dataset(env, path)
        if horizon < 1 or horizon % interval:
            raise ValueError(f"chunk_size must be a positive multiple of {interval}")
        rgb = data["observations"]
        if rgb.ndim != 5 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB [frames, cameras, height, width, 3]")
        self.cameras = env["cameras"]
        if not self.cameras or not all(0 <= i < rgb.shape[1] for i in self.cameras):
            raise ValueError("Invalid camera selection")
        self.rgb = rgb
        self.steps, self.images, self.ends = steps, images, ends
        self.horizon, self.discount = horizon, discount
        actions = data["actions"]
        self.rewards, self.masks = data["rewards"], data["masks"]
        # UR5e and Robotiq precede all scene objects in both manipulation suites.
        self.states = np.concatenate(
            [data[k] for k in ("qpos", "qvel")], axis=1
        ).astype(np.float32)
        if "button_states" in data:
            self.states = np.column_stack((self.states, data["button_states"])).astype(
                np.float32
            )
        self.robot = np.r_[0:14, data["qpos"].shape[1] : data["qpos"].shape[1] + 14]
        if stats is None:
            mean = self.states.mean(0, dtype=np.float64).astype(np.float32)
            scale = self.states.std(0, dtype=np.float64).astype(np.float32).clip(1e-5)
            if env["suite"] == "ocbench":
                low, high = np.percentile(actions, [1, 99], axis=0).astype(np.float32)
                low[-1], high[-1] = -1, 1
                center, radius = (high + low) / 2, (high - low) / 2
                limit = np.full_like(center, 5)
                limit[-1] = 1
            else:
                center = np.zeros(actions.shape[1], np.float32)
                radius = limit = np.ones_like(center)
            stats = {
                k: torch.from_numpy(v)
                for k, v in dict(
                    mean=mean,
                    scale=scale,
                    robot=self.robot,
                    center=center,
                    radius=radius,
                    limit=limit,
                ).items()
            }
        if not np.array_equal(self.robot, stats["robot"].numpy()) or (
            self.states.shape[1] != stats["mean"].numel()
            or actions.shape[1] != stats["center"].numel()
        ):
            raise ValueError("Replay data dimensions do not match the expert dataset")
        self.stats = stats
        self.limit = stats["limit"].numpy()
        self.states = (self.states - stats["mean"].numpy()) / stats["scale"].numpy()
        normalized = (actions - stats["center"].numpy()) / stats["radius"].numpy().clip(
            1e-6
        )
        self.actions = np.clip(normalized, -self.limit, self.limit)

    def sample(self, rng, size, device):
        idx = rng.integers(len(self.steps), size=size)
        start, end = self.steps[idx], self.ends[idx]
        t = np.arange(self.horizon)
        indices = start[:, None] + t
        pad = indices >= end[:, None]
        indices = np.minimum(indices, end[:, None] - 1)
        survival = np.where(pad, 0, self.masks[indices]).cumprod(1)
        weights = np.column_stack((np.ones(size), survival[:, :-1])) * self.discount**t
        rewards = (weights * np.where(pad, 0, self.rewards[indices])).sum(1)
        # Endpoints have RGB but no qpos in OCBench. Stop bootstrapping there.
        more = start + self.horizon < end
        next_idx = np.where(more, start + self.horizon, start)
        batch = dict(
            state=self.states[start][:, self.robot],
            critic=self.states[start],
            next_critic=self.states[next_idx],
            reward=rewards.astype(np.float32),
            bootstrap=(more * survival[:, -1] * self.discount**self.horizon).astype(
                np.float32
            ),
            action=np.where(pad[:, :, None], 0, self.actions[indices]),
            action_is_pad=pad,
        )
        for camera in self.cameras:
            batch[f"observation.images.camera{camera + 1}"] = self.rgb[
                self.images[idx], camera
            ].transpose(0, 3, 1, 2)
        return {k: torch.as_tensor(v, device=device) for k, v in batch.items()}
