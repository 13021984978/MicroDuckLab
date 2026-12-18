"""Offline DLC packaging: validation, job template and bundle contents."""
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from training_studio import dlc


class DlcValidationTests(unittest.TestCase):
    def test_empty_config_reports_every_missing_field(self):
        result = dlc.validate(dlc.default_config())
        self.assertFalse(result["ready"])
        self.assertEqual(sorted(result["missing"]), sorted(dlc.REQUIRED))

    def test_complete_config_is_ready(self):
        cfg = dict(dlc.default_config(), image="registry/x:1", workspace_id="ws-1",
                   quota_id="q-1", output_uri="oss://bucket/out")
        self.assertEqual(dlc.validate(cfg), {"ready": True, "missing": []})

    def test_bad_resources_are_reported(self):
        cfg = dict(dlc.default_config(), image="i", workspace_id="w", quota_id="q",
                   output_uri="oss://b", gpus=0)
        self.assertIn("gpus", dlc.validate(cfg)["missing"])


class DlcBundleTests(unittest.TestCase):
    def setUp(self):
        self.run = {"id": "abcdef123456", "recipe_id": "standup-recovery",
                    "task_id": "Mjlab-StandUp-Flat-MicroDuck",
                    "experiment_name": "microduck_stand",
                    "config": {"num_envs": 64, "iterations": 5, "save_interval": 1,
                               "seed": 42, "learning_rate": 0.001,
                               "rewards": {"height_stand_l1": 8.0}}}
        self.checkpoint = {"id": "model-4", "name": "model_4.pt", "iteration": 4}
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "dlc-job-bundle.zip"

    def tearDown(self):
        self.tmp.cleanup()

    def test_bundle_contents_and_hashes(self):
        result = dlc.build_bundle(self.out, run=self.run, checkpoint=self.checkpoint,
                                  config=self.run["config"], dlc={},
                                  motion={"kind": "skill", "skill": {"support_side": "left",
                                          "lift_height_m": 0.01, "hold_seconds": 3.0},
                                          "initial_pose": "prone"})
        self.assertFalse(result["ready"])
        with zipfile.ZipFile(self.out) as archive:
            names = set(archive.namelist())
            self.assertTrue({"dlc-job.json", "train.json", "motion.json", "rewards.json",
                             "run.sh", "manifest.json", "motion/skill.json"} <= names)
            manifest = json.loads(archive.read("manifest.json"))
            for entry in manifest["files"]:
                self.assertEqual(hashlib.sha256(archive.read(entry["path"])).hexdigest(),
                                 entry["sha256"])
            job = json.loads(archive.read("dlc-job.json"))
            self.assertEqual(job["engine"]["command"], "sh run.sh")
            self.assertEqual(job["training"]["task_id"], "Mjlab-StandUp-Flat-MicroDuck")
            script = archive.read("run.sh").decode()
            self.assertIn("--env.rewards.height-stand-l1.weight", script)
            self.assertIn("--env.commands.twist.support-side", script)
            motion = json.loads(archive.read("motion.json"))
            self.assertEqual(motion["initial_pose"], "prone")

    def test_track_motion_adds_period_flag(self):
        argv = dlc.train_argv("Mjlab-Track-Flat-MicroDuck-HD1910",
                              {"num_envs": 64, "iterations": 5, "save_interval": 1,
                               "seed": 42, "learning_rate": 0.001},
                              {"track": {"period_s": 4.0}})
        self.assertIn("--env.commands.twist.track-path", argv)
        self.assertEqual(argv[argv.index("--env.commands.twist.period-s") + 1], "4.0")


if __name__ == "__main__":
    unittest.main()