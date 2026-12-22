"""Evaluate BC and guided actions on the same episode seeds for one checkpoint."""

import argparse

import numpy as np
import torch

from .advantage_guidance import AdvantageGuidance
from .data import Chunks
from .evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--dataset")
    parser.add_argument("--seed", type=int, help="First evaluation episode seed")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--weights", nargs="+", type=float, default=[0, 1.5])
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    dataset = Chunks(
        cfg["env"], cfg["train"]["chunk_size"], cfg["ag"]["discount"], args.dataset
    )
    if any(not torch.equal(v, saved["stats"][k]) for k, v in dataset.stats.items()):
        raise ValueError("Checkpoint normalization mismatch")
    example = dataset.sample(np.random.default_rng(0), 1, args.device)
    agent = AdvantageGuidance(cfg, example, dataset.stats["limit"], args.device)
    agent.load_state_dict(saved["agent"])
    agent.eval()
    for weight in args.weights:
        torch.manual_seed(cfg["train"]["seed"])
        agent.ag["guidance_weight"] = weight
        result = evaluate(
            agent, cfg, dataset.stats, episodes=args.episodes, seed=args.seed
        )
        print(dict(step=saved["step"], weight=weight, **result), flush=True)


if __name__ == "__main__":
    main()
