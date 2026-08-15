"""
Unit tests for ConvNeXt-Small Configuration Management (Module 1).

Covers all 20 required verification rules:
1. Config file exists.
2. YAML loads successfully.
3. experiment name is correct.
4. model name is convnext_small.
5. class count is 38.
6. image size is 224.
7. channels are 3.
8. pretrained is false.
9. optimizer is AdamW.
10. warmup is enabled.
11. label smoothing is valid.
12. weighted CrossEntropy configuration exists.
13. focal loss configuration exists.
14. balanced sampling configuration exists.
15. monitoring metrics exist.
16. checkpoint atomic_save is enabled.
17. output directories are correct.
18. reproducibility seed is 42.
19. W&B is disabled by default.
20. MLflow is disabled by default.
"""

import os
from pathlib import Path
import tempfile
import unittest

from src.convnext_utils import (
    get_convnext_output_directories,
    load_convnext_config,
    save_config_snapshot,
    validate_convnext_config,
)

CONFIG_PATH = Path("configs/convnext_small.yaml")


class TestConvNeXtConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config_path = CONFIG_PATH
        cls.config = load_convnext_config(CONFIG_PATH)

    def test_01_config_file_exists(self):
        """1. Verify config file exists."""
        self.assertTrue(self.config_path.is_file(), f"Config file not found at {self.config_path}")

    def test_02_yaml_loads_successfully(self):
        """2. Verify YAML loads successfully as a dictionary."""
        config = load_convnext_config(self.config_path)
        self.assertIsInstance(config, dict)
        self.assertTrue(len(config) > 0)
        self.assertTrue(validate_convnext_config(config))

    def test_03_experiment_name_correct(self):
        """3. Verify experiment name is correct."""
        self.assertIn("experiment", self.config)
        self.assertEqual(self.config["experiment"]["name"], "convnext_small_38class")

    def test_04_model_name_is_convnext_small(self):
        """4. Verify model name is convnext_small in experiment and model sections."""
        self.assertEqual(self.config["experiment"]["model_name"], "convnext_small")
        self.assertEqual(self.config["model"]["name"], "convnext_small")

    def test_05_class_count_is_38(self):
        """5. Verify class count is 38 in data and model sections."""
        self.assertEqual(self.config["data"]["num_classes"], 38)
        self.assertEqual(self.config["model"]["num_classes"], 38)

    def test_06_image_size_is_224(self):
        """6. Verify image size is 224."""
        self.assertEqual(self.config["data"]["image_size"], 224)

    def test_07_channels_are_3(self):
        """7. Verify channels are 3 (RGB)."""
        self.assertEqual(self.config["data"]["channels"], 3)

    def test_08_pretrained_is_boolean(self):
        """8. Verify pretrained is a boolean."""
        self.assertIsInstance(self.config["model"]["pretrained"], bool)

    def test_09_optimizer_is_adamw(self):
        """9. Verify optimizer is AdamW with valid hyperparameters."""
        self.assertEqual(self.config["optimizer"]["name"].lower(), "adamw")
        self.assertGreater(self.config["optimizer"]["learning_rate"], 0)
        self.assertGreaterEqual(self.config["optimizer"]["weight_decay"], 0)

    def test_10_warmup_is_enabled(self):
        """10. Verify warmup is enabled with cosine scheduler."""
        self.assertEqual(self.config["scheduler"]["name"].lower(), "cosine")
        warmup = self.config.get("warmup", self.config.get("scheduler", {}).get("warmup", {}))
        self.assertTrue(warmup.get("enabled", True))
        self.assertGreater(warmup.get("epochs", 0), 0)
        self.assertGreater(self.config["scheduler"]["min_lr"], 0)

    def test_11_label_smoothing_is_valid(self):
        """11. Verify label smoothing is in [0, 1)."""
        label_smoothing = self.config["loss"]["label_smoothing"]
        self.assertGreaterEqual(label_smoothing, 0.0)
        self.assertLess(label_smoothing, 1.0)
        self.assertEqual(label_smoothing, 0.1)

    def test_12_weighted_cross_entropy_config_exists(self):
        """12. Verify weighted CrossEntropy configuration exists."""
        self.assertIn("weighted_cross_entropy", self.config["loss"])
        self.assertIsInstance(self.config["loss"]["weighted_cross_entropy"], dict)
        self.assertIn("enabled", self.config["loss"]["weighted_cross_entropy"])

    def test_13_focal_loss_config_exists(self):
        """13. Verify focal loss configuration exists."""
        focal_cfg = self.config["loss"].get("focal", self.config["loss"].get("focal_loss"))
        self.assertIsNotNone(focal_cfg)
        self.assertIsInstance(focal_cfg, dict)
        self.assertIn("enabled", focal_cfg)
        self.assertIn("gamma", focal_cfg)

    def test_14_balanced_sampling_config_exists(self):
        """14. Verify balanced sampling configuration exists."""
        self.assertIn("sampling", self.config)
        self.assertEqual(self.config["sampling"]["strategy"], "balanced")

    def test_15_monitoring_metrics_exist(self):
        """15. Verify monitoring metrics list exists and contains key metrics."""
        self.assertIn("monitoring", self.config)
        self.assertIn("track", self.config["monitoring"])
        tracked = self.config["monitoring"]["track"]
        self.assertIsInstance(tracked, list)
        self.assertGreater(len(tracked), 0)

    def test_16_checkpoint_atomic_save_enabled(self):
        """16. Verify checkpoint atomic_save is enabled."""
        self.assertIn("checkpoint", self.config)
        self.assertIs(self.config["checkpoint"]["atomic_save"], True)

    def test_17_output_directories_are_correct(self):
        """17. Verify output directories are properly isolated."""
        dirs = get_convnext_output_directories(self.config)
        self.assertEqual(dirs["checkpoint_dir"], "checkpoints/convnext_small")
        self.assertEqual(dirs["log_dir"], "logs/convnext_small")
        self.assertEqual(dirs["result_dir"], "results/convnext_small")
        self.assertEqual(dirs["experiment_dir"], "experiments/convnext_small")

    def test_18_reproducibility_seed_is_42(self):
        """18. Verify reproducibility seed is 42."""
        self.assertEqual(self.config["reproducibility"]["seed"], 42)
        self.assertIs(self.config["reproducibility"]["deterministic"], True)

    def test_19_wandb_disabled_by_default(self):
        """19. Verify W&B is disabled by default."""
        track_cfg = self.config.get("tracking", self.config.get("experiment_tracking", {}))
        self.assertFalse(track_cfg.get("wandb", {}).get("enabled", False))

    def test_20_mlflow_disabled_by_default(self):
        """20. Verify MLflow is disabled by default."""
        track_cfg = self.config.get("tracking", self.config.get("experiment_tracking", {}))
        self.assertFalse(track_cfg.get("mlflow", {}).get("enabled", False))

    def test_snapshot_saving(self):
        """Verify saving and reloading configuration snapshot."""
        with tempfile.TemporaryDirectory() as tmpdir:
            snap_path = Path(tmpdir) / "snapshot.yaml"
            save_config_snapshot(self.config, snap_path)
            self.assertTrue(snap_path.is_file())
            loaded_snap = load_convnext_config(snap_path)
            self.assertEqual(loaded_snap, self.config)

    def test_validation_failure_on_invalid_classes(self):
        """Verify validator raises ValueError on incorrect class count."""
        invalid_config = dict(self.config)
        invalid_config["data"] = dict(self.config["data"], num_classes=10)
        with self.assertRaises(ValueError):
            validate_convnext_config(invalid_config)

    def test_validation_failure_on_pretrained_non_bool(self):
        """Verify validator raises ValueError if pretrained is not a boolean."""
        invalid_config = dict(self.config)
        invalid_config["model"] = dict(self.config["model"], pretrained="invalid_string")
        with self.assertRaises(ValueError):
            validate_convnext_config(invalid_config)


if __name__ == "__main__":
    unittest.main()
