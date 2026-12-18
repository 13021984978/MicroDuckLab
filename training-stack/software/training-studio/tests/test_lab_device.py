"""The lab's training-device setting: one file both apps read."""
import json
import tempfile
import unittest
from pathlib import Path

from training_studio import service as service_module
from training_studio.config import StudioError
from training_studio.service import StudioService


class LabDeviceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.file = self.root / "lab-training.json"
        self._saved = service_module.LAB_TRAINING_FILE
        service_module.LAB_TRAINING_FILE = self.file
        self.service = StudioService(self.root / "state", self.root / "engine", demo=True)

    def tearDown(self):
        self.service.shutdown()
        service_module.LAB_TRAINING_FILE = self._saved
        self.tmp.cleanup()

    def test_defaults_to_gpu_when_nothing_was_chosen(self):
        self.assertEqual(self.service.lab_training()["device"], "cuda")

    def test_roundtrip_writes_the_shared_file(self):
        saved = self.service.save_lab_training_device({"device": "cpu"})
        self.assertEqual(saved["device"], "cpu")
        self.assertEqual(json.loads(self.file.read_text())["device"], "cpu")
        self.assertEqual(self.service.lab_training()["device"], "cpu")

    def test_unknown_device_is_rejected_and_does_not_touch_the_file(self):
        self.service.save_lab_training_device({"device": "cpu"})
        with self.assertRaises(StudioError):
            self.service.save_lab_training_device({"device": "tpu"})
        self.assertEqual(json.loads(self.file.read_text())["device"], "cpu")

    def test_state_carries_the_setting(self):
        self.service.save_lab_training_device({"device": "cpu"})
        self.assertEqual(self.service.state()["lab_training"]["device"], "cpu")


if __name__ == "__main__":
    unittest.main()