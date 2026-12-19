"""Regression tests for sparse RGB sampling without dataset or weight downloads."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from .data import Chunks


class SparseFramesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "episodes.npz"
        self.env = dict(
            name="visual-block-single-task1-v0", suite="ocbench", cameras=[1]
        )
        # Episode lengths 3 and 2 with a final RGB endpoint in each.
        np.savez(
            self.path,
            observations=np.arange(5, dtype=np.uint8)[:, None, None, None, None]
            * np.ones((5, 2, 4, 4, 3), np.uint8),
            observation_interval=2,
            terminals=[0, 0, 1, 0, 1],
            masks=np.array([1, 1, 0, 1, 0], np.float32),
            actions=np.ones((5, 7), np.float32),
            rewards=np.arange(1, 6, dtype=np.float32),
            qpos=np.zeros((5, 21)),
            qvel=np.zeros((5, 20)),
        )

    def test_alignment_and_returns(self):
        data = Chunks(self.env, 2, 0.5, self.path)
        rng = Mock()
        rng.integers.return_value = np.arange(3)
        batch = data.sample(rng, 3, "cpu")
        rgb = batch["observation.images.camera2"]
        self.assertEqual(tuple(rgb.shape), (3, 3, 4, 4))
        self.assertEqual(rgb[:, 0, 0, 0].tolist(), [0, 1, 3])
        self.assertEqual(batch["state"].shape[1], 28)
        self.assertEqual(
            batch["action_is_pad"].tolist(),
            [[False, False], [False, True], [False, False]],
        )
        self.assertEqual(batch["action"][1, 1].abs().sum().item(), 0)
        self.assertEqual(batch["reward"].tolist(), [2, 3, 6.5])
        self.assertEqual(batch["bootstrap"].tolist(), [0.25, 0, 0])

    def test_invalid_horizon(self):
        with self.assertRaisesRegex(ValueError, "multiple"):
            Chunks(self.env, 3, 0.5, self.path)
