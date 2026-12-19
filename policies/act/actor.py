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
        return ACTPolicy(ACTConfig(**options))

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
