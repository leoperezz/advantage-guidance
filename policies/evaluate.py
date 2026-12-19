"""Run the policy on live RGB and proprioception in the Gymnasium CPU simulator."""

import numpy as np
import torch


def make_env(env):
    name = env["name"]
    if env["suite"] == "ocbench":
        import ocbench

        family, _, _, _ = ocbench.parse_env_spec(name)
        return ocbench.make(name.replace(f"{family}-", f"{family}-cpu-", 1))
    import ogbench

    return ogbench.make_env_and_datasets(name, env_only=True)


@torch.no_grad()
def evaluate(agent, cfg, stats, episodes=1, max_steps=None):
    env = make_env(cfg["env"])
    device = agent.limit.device
    successes = []
    try:
        for i in range(episodes):
            rgb, _ = env.reset(seed=cfg["train"]["seed"] + i)
            success = False
            steps = 0
            done = False
            while not done:
                data = env.unwrapped.data
                robot = stats["robot"]
                state = torch.from_numpy(np.concatenate((data.qpos, data.qvel))).float()
                state = (state[robot] - stats["mean"][robot]) / stats["scale"][robot]
                batch = {"state": state[None].to(device)}
                if rgb.ndim == 3:
                    rgb = rgb[None]
                for camera in cfg["env"]["cameras"]:
                    batch[f"observation.images.camera{camera + 1}"] = torch.as_tensor(
                        rgb[camera].transpose(2, 0, 1).copy(), device=device
                    )[None]
                actions = agent.sample_actions(batch)[0].cpu()
                actions = actions * stats["radius"] + stats["center"]
                if not torch.isfinite(actions).all():
                    raise RuntimeError("Non-finite actions during evaluation")
                for action in actions.clamp(-1, 1).numpy():
                    rgb, _, terminated, truncated, info = env.step(action)
                    success |= bool(info["success"])
                    steps += 1
                    done = (
                        terminated
                        or truncated
                        or (max_steps is not None and steps >= max_steps)
                    )
                    if done:
                        break
            successes.append(success)
    finally:
        env.close()
    return {"success_rate": float(np.mean(successes)), "episodes": episodes}
