import json
import tempfile
import unittest
from pathlib import Path

from training_studio.config import RECIPE_BY_ID, StudioError, recipe_config
from training_studio.tracks import (SCHEMA, TrackStore, track_command_contract,
                                    validate_track)


def track(**overrides):
    value = {"schema": SCHEMA, "name": "点头", "period_s": 3.0, "loop": False,
             "keyframes": [{"t": 0.0, "joints": {}},
                           {"t": 0.5, "joints": {"head_pitch": -0.5}},
                           {"t": 1.0, "joints": {}}]}
    value.update(overrides)
    return value


class ValidateTrackTest(unittest.TestCase):
    def test_accepts_and_rounds(self):
        result = validate_track(track())
        self.assertEqual(len(result["keyframes"]), 3)
        self.assertEqual(result["period_s"], 3.0)
        self.assertAlmostEqual(result["keyframes"][1]["joints"]["head_pitch"], -0.5)

    def test_rejects_bad_input(self):
        cases = {
            "schema": track(schema="other/v1"),
            "name": track(name="  "),
            "period low": track(period_s=0.5),
            "period high": track(period_s=21),
            "loop": track(loop="yes"),
            "one frame": track(keyframes=[{"t": 0.0, "joints": {}}]),
            "starts late": track(keyframes=[{"t": 0.2, "joints": {}}, {"t": 1.0, "joints": {}}]),
            "stops early": track(keyframes=[{"t": 0.0, "joints": {}}, {"t": 0.8, "joints": {}}]),
            "unsorted": track(keyframes=[{"t": 0.0, "joints": {}}, {"t": 0.7, "joints": {}},
                                         {"t": 0.5, "joints": {}}, {"t": 1.0, "joints": {}}]),
            "unknown joint": track(keyframes=[{"t": 0.0, "joints": {"tail": 1}},
                                              {"t": 1.0, "joints": {}}]),
            "angle": track(keyframes=[{"t": 0.0, "joints": {"left_knee": 4.0}},
                                      {"t": 1.0, "joints": {}}]),
            "extra key": track(keyframes=[{"t": 0.0, "joints": {}, "pose": {}},
                                          {"t": 1.0, "joints": {}}]),
            "bool angle": track(keyframes=[{"t": 0.0, "joints": {"left_knee": True}},
                                           {"t": 1.0, "joints": {}}]),
        }
        for label, value in cases.items():
            with self.subTest(label=label), self.assertRaises(StudioError):
                validate_track(value)


class StoreTest(unittest.TestCase):
    def test_save_load_list(self):
        with tempfile.TemporaryDirectory() as folder:
            store = TrackStore(folder)
            summary = store.save(track())
            self.assertEqual(len(summary["id"]), 12)
            self.assertEqual(store.list()[0]["name"], "点头")
            self.assertEqual(store.get(summary["id"])["keyframes"][1]["joints"]["head_pitch"], -0.5)
            updated = store.save(dict(track(name="点头 2"), id=summary["id"]))
            self.assertEqual(updated["name"], "点头 2")
            self.assertEqual(len(store.list()), 1)

    def test_delete_removes_only_that_track(self):
        with tempfile.TemporaryDirectory() as folder:
            store = TrackStore(folder)
            first = store.save(track())
            second = store.save(track(name="摇头"))
            store.delete(first["id"])
            self.assertEqual([t["id"] for t in store.list()], [second["id"]])
            with self.assertRaises(StudioError):
                store.get(first["id"])
            with self.assertRaises(StudioError):
                store.delete(first["id"])

    def test_missing_and_bad_id(self):
        with tempfile.TemporaryDirectory() as folder:
            store = TrackStore(folder)
            for value in ("000000000000", "../etc/passwd", "ABC"):
                with self.subTest(value=value), self.assertRaises(StudioError):
                    store.get(value)


class RecipeTest(unittest.TestCase):
    def test_track_recipe_is_registered_and_gated(self):
        recipe = RECIPE_BY_ID["hd1910-track"]
        self.assertTrue(recipe["track"])
        self.assertEqual(recipe["task_id"], "Mjlab-Track-Flat-MicroDuck-HD1910")
        self.assertEqual(recipe["experiment_name"], "microduck_hd1910_track")
        smoke = recipe_config("hd1910-track", {"num_envs": 4096, "iterations": 900}, "smoke")
        self.assertEqual((smoke["num_envs"], smoke["iterations"], smoke["save_interval"]), (64, 5, 1))

    def test_contract_mentions_phase_slots(self):
        contract = track_command_contract(validate_track(track()))
        self.assertEqual(contract["version"], "microduck.keyframe_track.v1")
        self.assertEqual(contract["action_size"], 14)
        self.assertEqual(contract["actor_observation_size"], 61)
        self.assertEqual(contract["phase_seconds"]["track"], 3.0)
        self.assertTrue(contract["runtime_adapter_required"])


if __name__ == "__main__":
    unittest.main()