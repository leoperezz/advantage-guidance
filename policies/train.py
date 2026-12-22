"""Train visual Advantage Guidance on one offline manipulation dataset."""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from .advantage_guidance import AdvantageGuidance
from .data import Chunks
from .evaluate import evaluate
from .experiment import latest_checkpoint, run_name, save_checkpoint, tracking


def main():
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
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
        "--steps", type=int, help="Override the total optimizer step count"
    )
    parser.add_argument(
        "--replay",
        action="append",
        default=[],
        help="Policy rollout NPZ. Repeat to include previous rounds.",
    )
    parser.add_argument(
        "--rollout",
        action="store_true",
        help="Run one live chunk after the smoke test or one episode at each checkpoint",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Checkpoint path or latest in the output directory",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.steps is not None:
        cfg["train"]["steps"] = args.steps
    train_policy(
        cfg,
        device=args.device,
        dataset_path=args.dataset,
        replay_paths=args.replay,
        output=args.output,
        resume=args.resume,
        smoke=args.smoke,
        rollout=args.rollout,
    )


def train_policy(
    cfg,
    *,
    device,
    dataset_path=None,
    replay_paths=(),
    output=None,
    resume=None,
    smoke=False,
    rollout=False,
    commit=None,
):
    train = cfg["train"]
    for key in ("steps", "save_every", "log_every"):
        if train.get(key, 100) <= 0:
            raise ValueError(f"train.{key} must be positive")
    output = output or Path("exp") / "torch" / run_name(cfg)
    if resume == Path("latest"):
        resume = latest_checkpoint(output)
        if resume is None:
            raise FileNotFoundError(f"No checkpoint in {output}")
    if not smoke and not resume and latest_checkpoint(output):
        raise FileExistsError(
            f"Checkpoints in {output}. Use --resume latest or choose a new run_name"
        )
    previous_id = None
    torch.manual_seed(train["seed"])
    rng = np.random.default_rng(train["seed"])
    dataset = Chunks(
        cfg["env"], train["chunk_size"], cfg["ag"]["discount"], dataset_path
    )
    if replay_paths and (not resume or train["batch_size"] < 2):
        raise ValueError("Replay fine-tuning needs --resume and batch_size >= 2")
    replay = [
        Chunks(
            cfg["env"],
            train["chunk_size"],
            cfg["ag"]["discount"],
            path,
            stats=dataset.stats,
        )
        for path in replay_paths
    ]
    replay_sizes = np.array([len(shard.steps) for shard in replay])
    if replay and (replay_sizes == 0).any():
        raise ValueError("Replay shards must contain at least one sample")
    example = dataset.sample(rng, 1, device)
    agent = AdvantageGuidance(cfg, example, dataset.stats["limit"], device)
    steps = 1 if smoke else train["steps"]
    start = 0
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if any(
            saved["config"][k] != cfg[k] for k in ("model", "env", "policy", "ag")
        ) or any(
            not torch.equal(v, saved["stats"][k]) for k, v in dataset.stats.items()
        ):
            raise ValueError("Checkpoint configuration or normalization mismatch")
        if saved["config"]["train"]["chunk_size"] != train["chunk_size"]:
            raise ValueError("Checkpoint chunk size mismatch")
        previous_id = saved.get("wandb_id")
        agent.load_state_dict(saved["agent"])
        agent.optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
        rng.bit_generator.state = saved["rng"]
        torch.set_rng_state(saved["torch_rng"])
        if device.startswith("cuda") and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        del saved
    if smoke:
        steps = start + 1
    if start >= steps:
        print(f"Already at step {start}")
        return
    with tracking(cfg, previous_id) as run:
        if run:
            run.define_metric("train/*", step_metric="update")
            run.define_metric("eval/*", step_metric="update")
        for step in range(start + 1, steps + 1):
            batch_size = train["batch_size"]
            replay_count = batch_size // 2 if replay else 0
            batch = dataset.sample(rng, batch_size - replay_count, device)
            if replay:
                counts = rng.multinomial(
                    replay_count, replay_sizes / replay_sizes.sum()
                )
                parts = [batch] + [
                    shard.sample(rng, int(count), device)
                    for shard, count in zip(replay, counts)
                    if count
                ]
                batch = {key: torch.cat([part[key] for part in parts]) for key in batch}
            metrics = agent.update(batch)
            checkpoint = step % train["save_every"] == 0 or step == steps
            log = (
                step == start + 1
                or step % train.get("log_every", 100) == 0
                or checkpoint
            )
            if log:
                print(step, metrics, flush=True)
            if smoke:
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
            elif checkpoint:
                save_checkpoint(
                    output,
                    dict(
                        config=cfg,
                        wandb_id=run.id if run else previous_id,
                        stats=dataset.stats,
                        agent=agent.state_dict(),
                        optimizer=agent.optimizer.state_dict(),
                        step=step,
                        rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device)
                        if device.startswith("cuda")
                        else None,
                    ),
                    commit,
                )
            if log:
                values = {f"train/{key}": value for key, value in metrics.items()}
                if rollout and checkpoint:
                    result = evaluate(
                        agent,
                        cfg,
                        dataset.stats,
                        max_steps=train["chunk_size"] if smoke else None,
                    )
                    print(result, flush=True)
                    values.update(
                        {f"eval/{key}": value for key, value in result.items()}
                    )
                if run:
                    run.log({"update": step, **values})


if __name__ == "__main__":
    main()
