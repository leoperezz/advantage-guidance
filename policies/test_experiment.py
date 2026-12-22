"""Offline tests of checkpoint publication, tracking and Modal configuration."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from .experiment import latest_checkpoint, run_name, save_checkpoint, tracking
from .launch_modal import SOURCE, build_job


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        self.cfg = yaml.safe_load((SOURCE.parent / "configs/act.yaml").read_text())

    def test_checkpoint_commits_only_complete_files(self):
        published = []

        def commit():
            published.append(torch.load(latest_checkpoint(self.output))["step"])

        for step in (9, 10):
            save_checkpoint(self.output, {"step": step}, commit)
        with patch("torch.save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                save_checkpoint(self.output, {"step": 11}, commit)
        self.assertEqual(published, [9, 10])
        self.assertEqual(len(list(self.output.iterdir())), 2)
        (self.output / "step_22.pt.tmp").touch()
        self.assertEqual(latest_checkpoint(self.output).name, "step_10.pt")

    def test_run_name(self):
        self.assertEqual(run_name(self.cfg), "act-visual-block-single-task1-v0-seed42")
        self.cfg["run_name"] = "../other"
        with self.assertRaises(ValueError):
            run_name(self.cfg)

    @patch("wandb.init")
    def test_tracking(self, init):
        with tracking(self.cfg, None) as run:
            self.assertIsNone(run)
        init.assert_not_called()
        self.cfg["wandb"]["enabled"] = True
        tracking(self.cfg, "saved-id")
        self.assertEqual(init.call_args.kwargs["id"], "saved-id")
        self.assertEqual(init.call_args.kwargs["resume"], "allow")

    @patch.dict("os.environ", {"WANDB_API_KEY": ""})
    def test_modal_credentials(self):
        self.cfg["wandb"]["enabled"] = True
        with self.assertRaisesRegex(ValueError, "WANDB_API_KEY"):
            build_job(self.cfg)
        self.cfg["modal"]["wandb_secret"] = "test-secret"
        build_job(self.cfg)

    @patch("policies.train.train_policy")
    @patch("policies.experiment.latest_checkpoint", return_value=Path("step_9.pt"))
    def test_modal_resume(self, latest, train):
        _, job = build_job(self.cfg)
        dataset_path = "/runs/data/hanoi-triple.npz"
        job.local(self.cfg, False, True, dataset_path)
        latest.assert_called_once_with(Path("/runs/checkpoints") / run_name(self.cfg))
        self.assertEqual(train.call_args.kwargs["resume"], latest.return_value)
        self.assertEqual(train.call_args.kwargs["dataset_path"], dataset_path)
        self.assertTrue(train.call_args.kwargs["rollout"])
        self.assertTrue(callable(train.call_args.kwargs["commit"]))
        job.local(self.cfg, True, False)
        self.assertIsNone(train.call_args.kwargs["resume"])
        self.assertIsNone(train.call_args.kwargs["dataset_path"])
