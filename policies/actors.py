"""Load only the requested LeRobot policy."""


def build_actor(cfg, example, device):
    if cfg["model"] == "act":
        from .act import ACTActor

        return ACTActor(cfg, example, device)
    if cfg["model"] == "smolvla":
        from .smolvla import SmolVLAActor

        return SmolVLAActor(cfg, example, device)
    raise ValueError(f"Unknown model {cfg['model']!r}")
