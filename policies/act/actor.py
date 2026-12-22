"""ACT with a learned instruction token and guidance over action chunks."""

import torch
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.act.modeling_act import ACTConfig, ACTPolicy
from lerobot.utils.constants import OBS_ENV_STATE
from torch import nn
from torchvision.transforms.functional import normalize

from ..base import GuidedActor


class ACTActor(GuidedActor):
    def build_policy(self, cfg, options):
        if cfg["ag"]["num_imagined_actions"] != 1:
            raise ValueError("Use K = 1 for deterministic ACT inference")
        self.embedding = nn.Embedding(256, 32)
        self.language = nn.GRU(32, 64, batch_first=True)
        options["input_features"][OBS_ENV_STATE] = PolicyFeature(FeatureType.ENV, (64,))
        mode = cfg["ag"].get("conditioning", "concat")
        if mode not in ("concat", "adaln_residual"):
            raise ValueError(f"Unknown ACT conditioning mode: {mode}")
        policy = ACTPolicy(ACTConfig(**options))
        self.residual = (
            AdvantageResidual(policy.config.dim_model, self.action_dim)
            if mode == "adaln_residual"
            else None
        )
        return policy

    def encode_observations(self, batch, text):
        out = {
            k: normalize(
                batch[k].float() / 255, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
            )
            for k in self.camera_keys
        }
        state = batch["state"]
        size = len(state)
        tokens = torch.tensor(list(text.encode()), device=state.device)
        _, hidden = self.language(self.embedding(tokens)[None])
        out[OBS_ENV_STATE] = hidden[0].expand(size, -1)
        return out

    def guided_prediction(self, inputs, guide):
        return guide(self.policy.predict_action_chunk(inputs))

    @torch.no_grad()
    def _reference(self, batch, instruction=None):
        # Capture LeRobot's decoder tokens without changing its BC forward or KL loss.
        training = self.training
        self.eval()
        features = []
        handle = self.policy.model.action_head.register_forward_pre_hook(
            lambda module, args: features.append(args[0])
        )
        try:
            inputs = self.inputs(batch, instruction=instruction)
            base = self.policy.predict_action_chunk(inputs)
            return base, features[0]
        finally:
            handle.remove()
            self.train(training)

    def forward(self, batch, labels=None):
        if self.residual is None or labels is None:
            return super().forward(batch, labels)
        base, features = self._reference(batch)
        prediction = base + self.residual(features, labels)
        valid = ~batch["action_is_pad"].unsqueeze(-1)
        error = (prediction - batch["action"]).abs()
        return (error * valid).sum() / (valid.sum() * self.action_dim).clamp_min(1)

    @torch.no_grad()
    def sample(self, batch, weight=0.0, positive=1.0, negative=-1.0, instruction=None):
        if self.residual is None or not weight:
            return super().sample(batch, weight, positive, negative, instruction)
        base, features = self._reference(batch, instruction)
        pos = self.residual(features, base.new_full((len(base),), positive))
        neg = self.residual(features, base.new_full((len(base),), negative))
        return base + weight * (pos - neg)


class AdvantageResidual(nn.Module):
    """Modulate each ACT decoder token with the same continuous chunk label."""

    def __init__(self, width, action_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(1, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU()
        )
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Linear(width, width), nn.LayerNorm(width, elementwise_affine=False)
            )
            for _ in range(2)
        )
        self.modulations = nn.ModuleList(nn.Linear(128, 2 * width) for _ in self.layers)
        for proj in self.modulations:
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)
        self.output = nn.Linear(width, action_dim)

    def forward(self, features, labels):
        condition = self.encoder(labels[:, None])
        x = features
        for layer, proj in zip(self.layers, self.modulations):
            scale, shift = proj(condition).unsqueeze(1).chunk(2, dim=-1)
            x = torch.nn.functional.gelu(layer(x) * (1 + scale) + shift)
        return self.output(x)
