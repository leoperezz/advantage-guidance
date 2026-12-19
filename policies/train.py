"""Train visual Advantage Guidance on one offline manipulation dataset."""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from .advantage_guidance import AdvantageGuidance
from .data import Chunks
from .evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--dataset", help="Local training NPZ instead of automatic download"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One update and guided sampling without saving",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--rollout",
        action="store_true",
        help="Run one live chunk after the smoke test or one episode at each checkpoint",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Continue a saved run with the same model and dataset",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    train = cfg["train"]
    torch.manual_seed(train["seed"])
    rng = np.random.default_rng(train["seed"])
    dataset = Chunks(
        cfg["env"], train["chunk_size"], cfg["ag"]["discount"], args.dataset
    )
    example = dataset.sample(rng, 1, args.device)
    agent = AdvantageGuidance(cfg, example, dataset.stats["limit"], args.device)
    steps = 1 if args.smoke else train["steps"]
    output = args.output or Path("exp") / "torch" / cfg["model"] / cfg["env"]["name"]
    start = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if any(
            saved["config"][k] != cfg[k] for k in ("model", "env", "policy", "ag")
        ) or any(
            not torch.equal(v, saved["stats"][k]) for k, v in dataset.stats.items()
        ):
            raise ValueError("Checkpoint configuration or normalization mismatch")
        agent.load_state_dict(saved["agent"])
        agent.optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
        rng.bit_generator.state = saved["rng"]
        torch.set_rng_state(saved["torch_rng"])
        if args.device.startswith("cuda") and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], args.device)
        del saved
    if args.smoke:
        steps = start + 1
    for step in range(start + 1, steps + 1):
        batch = dataset.sample(rng, train["batch_size"], args.device)
        metrics = agent.update(batch)
        if step == start + 1 or step % 100 == 0:
            print(step, metrics, flush=True)
        if args.smoke:
            actions = agent.sample_actions(example)
            if (
                actions.shape != example["action"].shape
                or not torch.isfinite(actions).all()
            ):
                raise RuntimeError("Invalid guided actions")
            if not all(
                metrics[key + "_grad"] > 0 for key in ("actor", "critic", "value")
            ):
                raise RuntimeError("Missing gradient")
            print("Guided actions", tuple(actions.shape))
        elif step % train["save_every"] == 0 or step == steps:
            output.mkdir(parents=True, exist_ok=True)
            torch.save(
                dict(
                    config=cfg,
                    stats=dataset.stats,
                    agent=agent.state_dict(),
                    optimizer=agent.optimizer.state_dict(),
                    step=step,
                    rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(args.device)
                    if args.device.startswith("cuda")
                    else None,
                ),
                output / f"step_{step}.pt",
            )
        if args.rollout and (
            args.smoke or step % train["save_every"] == 0 or step == steps
        ):
            print(
                evaluate(
                    agent,
                    cfg,
                    dataset.stats,
                    max_steps=train["chunk_size"] if args.smoke else None,
                )
            )


if __name__ == "__main__":
    main()
