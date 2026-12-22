"""Launch a visual policy run from the same YAML used for local training."""

import argparse
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

SOURCE = Path(__file__).resolve().parent


def build_job(cfg):
    import modal

    settings = cfg["modal"]
    app = modal.App("advantage-guidance")
    volume = modal.Volume.from_name(settings["volume"], create_if_missing=True)
    secrets = []
    if cfg.get("wandb", {}).get("enabled"):
        if name := settings.get("wandb_secret"):
            secrets.append(
                modal.Secret.from_name(name, required_keys=["WANDB_API_KEY"])
            )
        elif key := os.getenv("WANDB_API_KEY"):
            secrets.append(modal.Secret.from_dict({"WANDB_API_KEY": key}))
        else:
            raise ValueError("Set WANDB_API_KEY or modal.wandb_secret before launching")

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "libgl1", "libegl1", "libglib2.0-0", "libglfw3")
        .uv_sync(uv_project_dir=str(SOURCE.parent), frozen=True)
        .env(
            {
                "PYTHONPATH": "/workspace",
                "MUJOCO_GL": "egl",
                "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics",
                "HF_HOME": "/runs/cache/huggingface",
                "XDG_CACHE_HOME": "/runs/cache",
            }
        )
        .workdir("/workspace")
    )
    # Only ship policy code. The selected YAML is passed as a function argument.
    for pattern in ("*.py", "act/*.py", "smolvla/*.py"):
        for path in sorted(SOURCE.glob(pattern)):
            image = image.add_local_file(
                path, f"/workspace/policies/{path.relative_to(SOURCE)}"
            )

    @app.function(
        image=image,
        gpu=settings["gpu"],
        cpu=settings["cpu"],
        memory=settings["memory_mb"],
        timeout=settings["timeout_seconds"],
        volumes={"/runs": volume},
        secrets=secrets,
        serialized=True,
        include_source=False,
    )
    def train(config, smoke, rollout, dataset_path=None):
        from pathlib import Path

        from policies.experiment import latest_checkpoint, run_name
        from policies.train import train_policy

        output = Path("/runs/checkpoints") / run_name(config)
        resume = (
            latest_checkpoint(output)
            if config["modal"]["resume"] and not smoke
            else None
        )
        train_policy(
            config,
            device="cuda",
            dataset_path=dataset_path,
            output=output,
            resume=resume,
            smoke=smoke,
            rollout=rollout,
            commit=volume.commit,
        )

    return app, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--dataset", help="Path to a training NPZ on the /runs volume")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rollout", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the job definition locally without contacting Modal",
    )
    args = parser.parse_args()
    if args.dataset:
        path = Path(args.dataset)
        if not path.is_relative_to("/runs") or ".." in path.parts:
            parser.error("--dataset must be an absolute path under /runs")
    load_dotenv(SOURCE.parent / ".env")
    import modal
    from .experiment import run_name

    cfg = yaml.safe_load(args.config.read_text())
    name = run_name(cfg)
    app, train = build_job(cfg)
    print(
        f"{name} on {cfg['modal']['gpu']} | {cfg['modal']['volume']}:/checkpoints/{name}"
    )
    if args.dry_run:
        return
    with modal.enable_output(), app.run(detach=args.detach):
        if args.detach:
            call = train.spawn(cfg, args.smoke, args.rollout, args.dataset)
            print(f"Submitted {call.object_id}")
        else:
            train.remote(cfg, args.smoke, args.rollout, args.dataset)


if __name__ == "__main__":
    main()
