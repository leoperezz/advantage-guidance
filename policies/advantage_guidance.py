"""Offline Advantage Guidance for LeRobot actors, following agents/advantage_guidance.py."""

from copy import deepcopy

import torch
from torch import nn

from .actors import build_actor


def mlp(width):
    return nn.Sequential(
        nn.Linear(width, 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Linear(128, 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Linear(128, 1),
    )


def repeat(batch, count):
    return {k: v.repeat_interleave(count, dim=0) for k, v in batch.items()}


class AdvantageGuidance(nn.Module):
    def __init__(self, cfg, batch, limit, device):
        super().__init__()
        self.ag = cfg["ag"]
        k = self.ag["num_imagined_actions"]
        if k < 1:
            raise ValueError("At least one imagined action is required")
        self.actor = build_actor(cfg, batch, device)
        width = batch["critic"].shape[1]
        self.value = mlp(width)
        self.critics = nn.ModuleList(
            mlp(width + batch["action"][0].numel()) for _ in range(2)
        )
        self.target = deepcopy(self.critics).requires_grad_(False)
        self.register_buffer("limit", limit)
        self.to(device)
        train = cfg["train"]
        self.clip = train["grad_clip"]
        self.optimizer = torch.optim.AdamW(
            [
                dict(params=self.actor.parameters(), lr=train["actor_lr"]),
                dict(params=self.critics.parameters(), lr=train["critic_lr"]),
                dict(params=self.value.parameters(), lr=train["value_lr"]),
            ],
            weight_decay=0.0,
        )

    def q(self, state, action, target=False):
        inputs = torch.cat((state, action.flatten(1)), dim=1)
        nets = self.target if target else self.critics
        return torch.cat([net(inputs) for net in nets], dim=1)

    @torch.no_grad()
    def candidates(self, batch):
        k = self.ag["num_imagined_actions"]
        size = len(batch["state"])
        imagined = self.actor.sample(repeat(batch, k)).clamp(-self.limit, self.limit)
        # State-major ordering keeps the real action first in each group.
        actions = torch.cat(
            (batch["action"][:, None], imagined.unflatten(0, (size, k))), dim=1
        )
        group = repeat(batch, k + 1)
        group["action"] = actions.flatten(0, 1).masked_fill(
            group["action_is_pad"][..., None], 0
        )
        q = self.q(group["critic"], group["action"], target=True).amin(1)
        advantage = q.view(size, k + 1) - self.value(batch["critic"])
        labels = (advantage - advantage.mean(1, keepdim=True)) / (
            advantage.std(1, correction=0, keepdim=True) + self.ag["adv_norm_eps"]
        )
        labels += self.ag["adv_gaussian_std"] * torch.randn_like(labels)
        return group, labels.flatten()

    def update(self, batch):
        self.train()
        self.optimizer.zero_grad(set_to_none=True)
        state, action = batch["critic"], batch["action"]
        with torch.no_grad():
            td = batch["reward"] + batch["bootstrap"] * self.value(
                batch["next_critic"]
            ).squeeze(1)
            q_min = self.q(state, action, target=True).amin(1)
        q_loss = (self.q(state, action) - td[:, None]).square().mean()
        diff = q_min - self.value(state).squeeze(1)
        expectile = self.ag["expectile"]
        v_loss = (
            torch.where(diff >= 0, expectile, 1 - expectile) * diff.square()
        ).mean()
        group, labels = self.candidates(batch)
        bc = self.actor(batch)
        # Release the first graph before the larger candidate forward.
        (q_loss + v_loss + self.ag["uncond_loss_weight"] * bc).backward()
        cond = self.actor(group, labels)
        cond.backward()
        norms = {}
        for name, module in zip(
            ("actor", "critic", "value"), (self.actor, self.critics, self.value)
        ):
            norms[name + "_grad"] = nn.utils.clip_grad_norm_(
                module.parameters(), self.clip, error_if_nonfinite=True
            ).item()
        self.optimizer.step()
        with torch.no_grad():
            for target, online in zip(
                self.target.parameters(), self.critics.parameters()
            ):
                target.lerp_(online, self.ag["tau"])
        return dict(
            critic=q_loss.item(),
            value=v_loss.item(),
            bc=bc.item(),
            conditional=cond.item(),
            **norms,
        )

    @torch.no_grad()
    def sample_actions(self, batch, instruction=None):
        return self.actor.sample(
            batch,
            self.ag["guidance_weight"],
            self.ag["cg_positive_adv"],
            self.ag["cg_negative_adv"],
            instruction,
        ).clamp(-self.limit, self.limit)
