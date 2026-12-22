import unittest

import torch

from .act import ACTActor


class ACTGuidanceTest(unittest.TestCase):
    def test_residual_isolated_and_guided(self):
        torch.manual_seed(0)
        cfg = {
            "env": {"instruction": "stack"},
            "ag": {"conditioning": "adaln_residual", "num_imagined_actions": 1},
            "policy": {
                "dim_model": 32,
                "dim_feedforward": 64,
                "n_heads": 4,
                "n_encoder_layers": 1,
                "n_decoder_layers": 1,
                "pretrained_backbone_weights": None,
            },
        }
        batch = {
            "state": torch.randn(2, 4),
            "action": torch.randn(2, 3, 2),
            "action_is_pad": torch.tensor([[False, False, True], [False] * 3]),
        }
        actor = ACTActor(cfg, batch, "cpu")
        base = actor.sample(batch)
        torch.testing.assert_close(base, actor.sample(batch, 1.5))
        labels = torch.tensor([1.0, -1.0])
        loss = actor(batch, labels)
        loss.backward()
        self.assertTrue(actor.training)
        self.assertTrue(all(p.grad is None for p in actor.policy.parameters()))
        self.assertGreater(actor.residual.modulations[0].weight.grad.norm().item(), 0)
        torch.optim.SGD(actor.residual.parameters(), lr=0.1).step()
        guided = actor.sample(batch, 1.5)
        self.assertFalse(torch.allclose(guided, base))
        torch.testing.assert_close(actor.sample(batch), base)
        torch.testing.assert_close(actor.sample(batch, 1.5, 1.0, 1.0), base)
        loss = actor(batch, labels)
        batch["action"][0, -1] = 999
        torch.testing.assert_close(actor(batch, labels), loss)
