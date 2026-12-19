"""Run naming, checkpoint publication and optional experiment tracking."""

import re
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def run_name(cfg):
    name = cfg.get("run_name") or (
        f"{cfg['model']}-{cfg['env']['name']}-seed{cfg['train']['seed']}"
    )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError(
            "Use letters, digits, dots, underscores or hyphens in run_name"
        )
    return name


def latest_checkpoint(output):
    candidates = (
        path
        for path in output.glob("step_*.pt")
        if path.is_file() and re.fullmatch(r"step_[0-9]+\.pt", path.name)
    )
    return max(candidates, key=lambda path: int(path.stem[5:]), default=None)


def save_checkpoint(output, state, commit=None):
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"step_{state['step']}.pt"
    with NamedTemporaryFile(dir=output, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        torch.save(state, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    if commit:
        commit()
    print(f"Saved {path}", flush=True)


def tracking(cfg, previous_id):
    settings = cfg.get("wandb", {})
    if not settings.get("enabled"):
        return nullcontext()
    import wandb

    return wandb.init(
        project=settings["project"],
        entity=settings.get("entity"),
        name=run_name(cfg),
        config=cfg,
        id=previous_id,
        resume="allow" if previous_id else None,
    )
