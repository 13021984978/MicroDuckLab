"""Reward overrides, the stand-up recipe and the deployment bundle descriptors."""
import json
import unittest

from training_studio.bundle import deployment_contract, policy_manifest
from training_studio.commands import build_train_argv
from training_studio.config import (RECIPE_BY_ID, StudioError, recipe_config,
                                    validate_rewards)


class RewardConfigTests(unittest.TestCase):
    def test_unknown_term_is_rejected(self):
        with self.assertRaises(StudioError):
            validate_rewards("standup-recovery", {"not_a_term": 1.0})

    def test_non_finite_and_out_of_range_are_rejected(self):
        for value in (float("nan"), float("inf"), 1e9, True, "3"):
            with self.subTest(value=value), self.assertRaises(StudioError):
                validate_rewards("standup-recovery", {"height_stand_l1": value})

    def test_only_overrides_are_kept(self):
        self.assertEqual(validate_rewards("standup-recovery", {}), {})
        self.assertEqual(validate_rewards("standup-recovery", None), {})
        self.assertEqual(validate_rewards("standup-recovery", {"upright_sharp": 2}), {"upright_sharp": 2.0})

    def test_recipes_without_reward_schema_reject_overrides(self):
        with self.assertRaises(StudioError):
            validate_rewards("hd1910-flat", {"height_stand_l1": 1.0})
        self.assertEqual(validate_rewards("hd1910-flat", {}), {})

    def test_smoke_keeps_reward_overrides_but_forces_short_run(self):
        cfg = recipe_config("standup-recovery", {"rewards": {"height_stand_l1": 8.0}}, "smoke")
        self.assertEqual((cfg["num_envs"], cfg["iterations"], cfg["save_interval"]), (64, 5, 1))
        self.assertEqual(cfg["rewards"], {"height_stand_l1": 8.0})

    def test_training_argv_carries_kebab_case_reward_flags(self):
        run = {"id": "abcdef123456", "recipe_id": "standup-recovery",
               "task_id": RECIPE_BY_ID["standup-recovery"]["task_id"],
               "config": {"rewards": {"height_stand_l1": 8.0, "com_upward_velocity": 1.25}},
               "kind": "train", "skill": None}
        argv = build_train_argv(run, "/tmp/engine")
        self.assertIn("--env.rewards.height-stand-l1.weight", argv)
        self.assertEqual(argv[argv.index("--env.rewards.height-stand-l1.weight") + 1], "8.0")
        self.assertIn("--env.rewards.com-upward-velocity.weight", argv)
        self.assertNotIn("--env.rewards.gentle-rise.weight", argv)


class BundleDescriptorTests(unittest.TestCase):
    def setUp(self):
        self.recipe = RECIPE_BY_ID["standup-recovery"]
        self.run = {"id": "abcdef123456", "recipe_id": "standup-recovery",
                    "task_id": self.recipe["task_id"], "mode": "real", "skill": None,
                    "config": {"num_envs": 2048, "iterations": 3000, "seed": 42,
                               "learning_rate": 0.001, "rewards": {"height_stand_l1": 8.0}}}
        self.checkpoint = {"id": "model-250", "name": "model_250.pt", "iteration": 250}
        self.provenance = {"created_at": "2026-11-13T00:00:00+00:00", "checkpoint_sha256": "abc",
                           "smoke_test_only": False, "experiment_name": "microduck_stand",
                           "engine_source": {"git_commit": "deadbeef"}, "evaluation_evidence": []}

    def test_manifest_matches_official_schema(self):
        manifest = policy_manifest(self.run, self.recipe, self.checkpoint, self.provenance)
        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(manifest["model_api"], 1)
        self.assertEqual((manifest["obs_len"], manifest["action_len"]), (61, 14))
        self.assertEqual(manifest["robot"]["control_hz"], 50)
        self.assertEqual(manifest["robot"]["servos"], "xl330")
        policy = manifest["policies"][0]
        self.assertEqual(policy["file"], "policy.onnx")
        self.assertEqual(policy["kind"], "episodic")
        self.assertEqual(policy["training"]["reward_overrides"], {"height_stand_l1": 8.0})

    def test_contract_matches_robot_importer_schema(self):
        contract = deployment_contract(self.run, self.recipe, self.checkpoint, self.provenance, [])
        self.assertEqual(contract["schema"], "microduck-deployment-contract/v1")
        self.assertEqual(contract["task"], self.run["task_id"])
        self.assertEqual((contract["input_dim"], contract["output_dim"]), (61, 14))
        self.assertEqual(contract["obs_normalizer"], "baked_in_onnx")
        self.assertIn(contract["task_adapter"], ("hd1910-v1", "hd1910-v2", "hd1910-official0151"))
        self.assertEqual(contract["onnx_metadata"]["joint_names"].count(","), 13)
        self.assertEqual(contract["slot"], "stand")
        self.assertEqual(len(contract["model"]["joints"]), 14)
        self.assertEqual(contract["model"]["actuators"][0]["parameter_file"]["sha256"],
                         "ef2d51adfb1cc0831b9b02ca19aa9176fceecdf725148d084378d7d9a64afceb")
        self.assertIn("joint_pos", contract["actions"])
        self.assertEqual(contract["action_ema_old_weight"], 0.7)
        self.assertEqual(contract["actions"]["action_ema_old_weight"], 0.7)
        self.assertEqual(set(contract["commands"]), {"twist", "head_pose", "body_pose"})
        self.assertEqual(len(contract["commands"]["body_pose"]["ranges"]), 6)
        self.assertIn("terms", contract["observations"])

    def test_template_keeps_hardware_fields_and_loses_its_own_policy(self):
        template = {"schema": "microduck-deployment-contract/v1", "task": "Mjlab-Velocity-Flat-MicroDuck",
                    "slot": "walk", "observations": {"terms": {"command": {"func": {"callable": "x"}}}},
                    "commands": {"twist": {"ranges": {"lin_vel_x": [-0.4, 0.4], "heading": [-3.14, 3.14]}},
                                 "head_pose": {"ranges": [[-0.05, 0.05]] * 4},
                                 "body_pose": {"ranges": [[-0.05, 0.05]] * 6}},
                    "model": {"joints": [], "actuators": [], "total_mass_kg": 0.82,
                              "bodies": [{"name": "trunk"}], "gear_backlash": {"left_knee": 0.01}},
                    "hardware_calibration": {"left_knee": 1.5},
                    "training_snapshot": {"iterations": 9000}}
        contract = deployment_contract(self.run, self.recipe, self.checkpoint, self.provenance, [],
                                       template=template)
        self.assertEqual(contract["task"], self.run["task_id"])
        self.assertEqual(contract["slot"], "stand")
        self.assertEqual(contract["model"]["total_mass_kg"], 0.82)
        self.assertEqual(contract["model"]["bodies"], [{"name": "trunk"}])
        self.assertEqual(contract["hardware_calibration"], {"left_knee": 1.5})
        self.assertEqual(contract["training_snapshot"], {"iterations": 9000})
        self.assertEqual(len(contract["model"]["joints"]), 14)
        self.assertEqual(contract["observations"]["terms"], {"command": {"func": {"callable": "x"}}})
        self.assertEqual(contract["commands"]["head_pose"]["ranges"], [[-0.05, 0.05]] * 4)
        self.assertEqual(contract["commands"]["twist"]["ranges"]["heading"], [-3.14, 3.14])
        self.assertEqual(contract["commands"]["twist"]["ranges"]["lin_vel_x"], [-0.01, 0.01])

    def test_without_template_commands_keep_board_shapes(self):
        contract = deployment_contract(self.run, self.recipe, self.checkpoint, self.provenance, [])
        self.assertEqual(len(contract["commands"]["head_pose"]["ranges"]), 4)
        self.assertEqual(len(contract["commands"]["body_pose"]["ranges"]), 6)
        self.assertIsInstance(contract["commands"]["body_pose"]["ranges"][0], list)
        self.assertIsInstance(contract["commands"]["twist"]["ranges"], dict)

    def test_policy_metadata_is_skipped_for_a_non_onnx_file(self):
        import tempfile
        from pathlib import Path
        from training_studio.bundle import ensure_policy_metadata
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "policy.onnx"
            fake.write_bytes(b"{}")
            self.assertFalse(ensure_policy_metadata(fake, {"action_filter": {}}))

if __name__ == "__main__":
    unittest.main()