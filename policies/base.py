"""Shared tensor layout, training loss and contrastive sampling for LeRobot actors."""

from abc import ABC, abstractmethod

import torch
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.utils.constants import OBS_STATE
from torch import nn


class GuidedActor(nn.Module, ABC):
    def __init__(self, cfg, example, device):
        super().__init__()
        self.instruction = cfg["env"]["instruction"].strip()
        if not self.instruction:
            raise ValueError("A task instruction is required")
        self.camera_keys = [k for k in example if k.startswith("observation.images.")]
        inputs = {
            k: PolicyFeature(FeatureType.VISUAL, tuple(example[k].shape[1:]))
            for k in self.camera_keys
        }
        # A flag distinguishes unconditional training from a zero advantage.
        state_dim = example["state"].shape[1] + 2
        inputs[OBS_STATE] = PolicyFeature(FeatureType.STATE, (state_dim,))
        horizon, self.action_dim = example["action"].shape[1:]
        options = dict(
            input_features=inputs,
            output_features={
                "action": PolicyFeature(FeatureType.ACTION, (self.action_dim,))
            },
            chunk_size=horizon,
            n_action_steps=horizon,
            device=device,
            **cfg["policy"],
        )
        self.policy = self.build_policy(cfg, options)
        self.to(device)

    @abstractmethod
    def build_policy(self, cfg, options):
        """Construct the model and any task encoders."""

    @abstractmethod
    def encode_observations(self, batch, text):
        """Return the policy-specific camera and language inputs."""

    @abstractmethod
    def guided_prediction(self, inputs, guide):
        """Combine the unconditional, positive and negative predictions."""

    def inputs(self, batch, labels=None, instruction=None):
        state = batch["state"]
        size = len(state)
        context = state.new_zeros(size, 2)
        if labels is not None:
            context[:, 0] = labels
            context[:, 1] = 1
        out = self.encode_observations(batch, instruction or self.instruction)
        out[OBS_STATE] = torch.cat((state, context), dim=1)
        return out

    def forward(self, batch, labels=None):
        inputs = self.inputs(batch, labels)
        return self.policy(
            dict(inputs, action=batch["action"], action_is_pad=batch["action_is_pad"])
        )[0]

    @torch.no_grad()
    def sample(self, batch, weight=0.0, positive=1.0, negative=-1.0, instruction=None):
        training = self.training
        self.eval()
        try:
            inputs = self.inputs(batch, instruction=instruction)
            if not weight:
                return self.policy.predict_action_chunk(inputs)
            # All three predictions see the same images, instruction and noise.
            state = inputs[OBS_STATE]
            triple = {k: torch.cat([v] * 3) for k, v in inputs.items()}
            triple[OBS_STATE][len(state) :, -1] = 1
            triple[OBS_STATE][len(state) : 2 * len(state), -2] = positive
            triple[OBS_STATE][2 * len(state) :, -2] = negative

            def guide(x):
                base, pos, neg = x.chunk(3)
                return base + weight * (pos - neg)

            return self.guided_prediction(triple, guide)
        finally:
            self.train(training)
