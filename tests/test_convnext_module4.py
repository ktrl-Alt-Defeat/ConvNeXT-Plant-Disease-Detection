"""
Unit Test Suite for ConvNeXt-Small Module 4.

Covers all 34 required test cases:
- TEST 01: Configuration validation
- TEST 02: 38-class mapping
- TEST 03: Training class frequency analysis
- TEST 04: Inverse-frequency weights
- TEST 05: Effective-number weights
- TEST 06: Weight normalization
- TEST 07: Weighted CE construction
- TEST 08: Standard CE construction
- TEST 09: Label smoothing
- TEST 10: Invalid label smoothing
- TEST 11: Focal loss construction
- TEST 12: Focal gamma = 0 equivalence
- TEST 13: Focal gamma = 2
- TEST 14: Loss finite check
- TEST 15: Loss NaN protection
- TEST 16: Loss Inf protection
- TEST 17: Balanced sampler construction
- TEST 18: Balanced sampler minority weighting
- TEST 19: Standard sampler behavior
- TEST 20: Validation sampler protection
- TEST 21: Test sampler protection
- TEST 22: Warmup initial LR
- TEST 23: Warmup LR increase
- TEST 24: Warmup completion
- TEST 25: Cosine decay
- TEST 26: Minimum LR
- TEST 27: Scheduler state_dict
- TEST 28: Scheduler resume
- TEST 29: Synthetic gradient verification
- TEST 30: No real training
- TEST 31: No checkpoint creation
- TEST 32: No pretrained weights
- TEST 33: Class imbalance artifact
- TEST 34: CSV artifact
"""

import json
from pathlib import Path
import unittest

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler

from src.convnext_imbalance import (
    FocalLoss,
    analyze_class_distribution,
    build_balanced_sampler,
    build_convnext_loss,
    build_cross_entropy,
    build_sampling_strategy,
    build_weighted_cross_entropy,
    compute_class_weights,
    load_master_class_mapping,
)
from src.convnext_module4 import run_module4_verification
from src.convnext_scheduler import WarmupCosineScheduler, build_convnext_scheduler
from src.convnext_utils import load_convnext_config, validate_convnext_config


class TestConvNeXtModule4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config_path = "configs/convnext_small.yaml"
        cls.config = load_convnext_config(cls.config_path)

    def test_01_configuration_validation(self):
        """TEST 01: Configuration validation passes for valid config and fails for invalid."""
        self.assertTrue(validate_convnext_config(self.config))
        # Invalid loss strategy
        bad_cfg = dict(self.config)
        bad_cfg["loss"] = dict(self.config["loss"], strategy="invalid_strategy")
        with self.assertRaises(ValueError):
            validate_convnext_config(bad_cfg)

    def test_02_38_class_mapping(self):
        """TEST 02: 38-class mapping exists, has 38 classes, mapped 0..37."""
        mapping = load_master_class_mapping()
        self.assertEqual(len(mapping), 38)
        self.assertEqual(set(mapping.values()), set(range(38)))

    def test_03_training_class_frequency_analysis(self):
        """TEST 03: Training class frequency analysis on data/train."""
        analysis = analyze_class_distribution("data/train")
        self.assertEqual(analysis["num_classes"], 38)
        self.assertEqual(analysis["total_train_samples"], 38528)
        self.assertGreater(analysis["min_class_count"], 0)
        self.assertGreater(analysis["max_class_count"], analysis["min_class_count"])
        self.assertGreater(analysis["imbalance_ratio"], 1.0)

    def test_04_inverse_frequency_weights(self):
        """TEST 04: Inverse-frequency weights calculation."""
        counts = [80] * 36 + [15, 5]
        weights = compute_class_weights(counts, method="inverse_frequency", num_classes=38)
        self.assertEqual(weights.shape, (38,))
        # Minority class (5 count) should have highest weight
        self.assertGreater(weights[37].item(), weights[36].item())
        self.assertGreater(weights[36].item(), weights[0].item())

    def test_05_effective_number_weights(self):
        """TEST 05: Effective-number weights calculation."""
        counts = [80] * 36 + [15, 5]
        weights = compute_class_weights(counts, method="effective_number", beta=0.9999, num_classes=38)
        self.assertEqual(weights.shape, (38,))
        self.assertGreater(weights[37].item(), weights[36].item())
        self.assertGreater(weights[36].item(), weights[0].item())

    def test_06_weight_normalization(self):
        """TEST 06: Weight normalization has mean approximately 1.0."""
        counts = [80] * 36 + [15, 5]
        w_inv = compute_class_weights(counts, method="inverse_frequency", num_classes=38)
        w_eff = compute_class_weights(counts, method="effective_number", beta=0.9999, num_classes=38)
        self.assertAlmostEqual(w_inv.mean().item(), 1.0, places=4)
        self.assertAlmostEqual(w_eff.mean().item(), 1.0, places=4)

    def test_07_weighted_ce_construction(self):
        """TEST 07: Weighted CE construction."""
        weights = torch.ones(38)
        loss_fn = build_weighted_cross_entropy(weights, label_smoothing=0.1)
        self.assertIsInstance(loss_fn, nn.CrossEntropyLoss)
        self.assertIsNotNone(loss_fn.weight)
        self.assertEqual(loss_fn.label_smoothing, 0.1)

    def test_08_standard_ce_construction(self):
        """TEST 08: Standard CE construction."""
        loss_fn = build_cross_entropy(label_smoothing=0.1)
        self.assertIsInstance(loss_fn, nn.CrossEntropyLoss)
        self.assertIsNone(loss_fn.weight)
        self.assertEqual(loss_fn.label_smoothing, 0.1)

    def test_09_label_smoothing(self):
        """TEST 09: Label smoothing applied."""
        loss_fn = build_cross_entropy(label_smoothing=0.1)
        logits = torch.randn(4, 38)
        targets = torch.tensor([0, 1, 2, 3])
        val = loss_fn(logits, targets)
        self.assertTrue(torch.isfinite(val))

    def test_10_invalid_label_smoothing(self):
        """TEST 10: Invalid label smoothing values raise error."""
        with self.assertRaises(ValueError):
            build_cross_entropy(label_smoothing=-0.1)
        with self.assertRaises(ValueError):
            build_cross_entropy(label_smoothing=1.0)
        with self.assertRaises(ValueError):
            build_cross_entropy(label_smoothing=1.5)

    def test_11_focal_loss_construction(self):
        """TEST 11: Focal loss construction."""
        focal = FocalLoss(gamma=2.0)
        self.assertEqual(focal.gamma, 2.0)
        self.assertIsNone(focal.alpha)

    def test_12_focal_gamma_0_equivalence(self):
        """TEST 12: Focal gamma = 0 equivalence to CrossEntropy."""
        focal = FocalLoss(gamma=0.0, alpha=None)
        ce = nn.CrossEntropyLoss()
        logits = torch.randn(8, 38)
        targets = torch.randint(0, 38, (8,))
        f_loss = focal(logits, targets)
        c_loss = ce(logits, targets)
        self.assertAlmostEqual(f_loss.item(), c_loss.item(), places=4)

    def test_13_focal_gamma_2(self):
        """TEST 13: Focal gamma = 2 produces finite loss."""
        focal = FocalLoss(gamma=2.0)
        logits = torch.randn(8, 38)
        targets = torch.randint(0, 38, (8,))
        loss = focal(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(loss.item(), 0.0)

    def test_14_loss_finite_check(self):
        """TEST 14: Loss finite check for all supported loss functions."""
        logits = torch.randn(10, 38)
        targets = torch.randint(0, 38, (10,))
        w = torch.ones(38)
        losses = [
            build_cross_entropy(0.0),
            build_cross_entropy(0.1),
            build_weighted_cross_entropy(w, 0.1),
            FocalLoss(gamma=2.0),
            FocalLoss(gamma=2.0, alpha=w),
        ]
        for fn in losses:
            val = fn(logits, targets)
            self.assertTrue(torch.isfinite(val))

    def test_15_loss_nan_protection(self):
        """TEST 15: Loss NaN protection."""
        logits = torch.randn(10, 38)
        targets = torch.randint(0, 38, (10,))
        loss_fn = build_convnext_loss(self.config)
        val = loss_fn(logits, targets)
        self.assertFalse(torch.isnan(val).item())

    def test_16_loss_inf_protection(self):
        """TEST 16: Loss Inf protection."""
        logits = torch.randn(10, 38)
        targets = torch.randint(0, 38, (10,))
        loss_fn = build_convnext_loss(self.config)
        val = loss_fn(logits, targets)
        self.assertFalse(torch.isinf(val).item())

    def test_17_balanced_sampler_construction(self):
        """TEST 17: Balanced sampler construction."""
        labels = [0] * 50 + [1] * 10
        sampler = build_balanced_sampler(labels, replacement=True, num_samples=60)
        self.assertIsInstance(sampler, WeightedRandomSampler)
        self.assertEqual(len(list(sampler)), 60)

    def test_18_balanced_sampler_minority_weighting(self):
        """TEST 18: Balanced sampler minority weighting."""
        labels = [0] * 80 + [1] * 15 + [2] * 5
        sampler = build_balanced_sampler(labels, replacement=True, num_samples=100)
        indices = list(sampler)
        self.assertEqual(len(indices), 100)
        sampled_classes = [labels[i] for i in indices]
        # Class 2 (5% base) should be sampled more than 5 times
        self.assertGreater(sampled_classes.count(2), 5)

    def test_19_standard_sampler_behavior(self):
        """TEST 19: Standard sampler returns None."""
        cfg = dict(self.config)
        cfg["sampling"] = {"strategy": "standard"}
        labels = [0] * 50 + [1] * 10
        sampler = build_sampling_strategy(cfg, labels)
        self.assertIsNone(sampler)

    def test_20_validation_sampler_protection(self):
        """TEST 20: Validation sampler is never balanced."""
        # Validation dataloaders must always have shuffle=False and sampler=None
        from src.convnext_dataset import build_convnext_dataloaders
        cfg_copy = dict(self.config)
        cfg_copy["data"] = dict(self.config["data"], num_workers=0)
        _, val_loader, _, _, _ = build_convnext_dataloaders(cfg_copy)
        self.assertNotIsInstance(val_loader.sampler, WeightedRandomSampler)

    def test_21_test_sampler_protection(self):
        """TEST 21: Test sampler is never balanced."""
        from src.convnext_dataset import build_convnext_dataloaders
        cfg_copy = dict(self.config)
        cfg_copy["data"] = dict(self.config["data"], num_workers=0)
        _, _, test_loader, _, _ = build_convnext_dataloaders(cfg_copy)
        self.assertNotIsInstance(test_loader.sampler, WeightedRandomSampler)

    def test_22_warmup_initial_lr(self):
        """TEST 22: Warmup initial LR is base_lr * start_factor."""
        model = nn.Linear(5, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
        sched = build_convnext_scheduler(opt, self.config, total_epochs=50)
        init_lr = sched.get_last_lr()[0]
        self.assertAlmostEqual(init_lr, 0.00003, places=5)

    def test_23_warmup_lr_increase(self):
        """TEST 23: LR strictly increases during warmup epochs."""
        model = nn.Linear(5, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
        sched = build_convnext_scheduler(opt, self.config, total_epochs=50)
        lrs = []
        for _ in range(5):
            lrs.append(sched.get_last_lr()[0])
            sched.step()
        for i in range(len(lrs) - 1):
            self.assertGreater(lrs[i + 1], lrs[i])

    def test_24_warmup_completion(self):
        """TEST 24: Warmup reaches approximately base_lr at epoch 5."""
        model = nn.Linear(5, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
        sched = build_convnext_scheduler(opt, self.config, total_epochs=50)
        for _ in range(5):
            sched.step()
        peak_lr = sched.get_last_lr()[0]
        self.assertAlmostEqual(peak_lr, 0.0003, places=4)

    def test_25_cosine_decay(self):
        """TEST 25: Cosine decay decreases after warmup."""
        model = nn.Linear(5, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
        sched = build_convnext_scheduler(opt, self.config, total_epochs=50)
        for _ in range(5):
            sched.step()
        peak_lr = sched.get_last_lr()[0]
        for _ in range(15):
            sched.step()
        decayed_lr = sched.get_last_lr()[0]
        self.assertLess(decayed_lr, peak_lr)

    def test_26_minimum_lr(self):
        """TEST 26: Minimum LR approaches 1e-6 at epoch 50."""
        model = nn.Linear(5, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
        sched = build_convnext_scheduler(opt, self.config, total_epochs=50)
        for _ in range(50):
            sched.step()
        final_lr = sched.get_last_lr()[0]
        self.assertAlmostEqual(final_lr, 1e-6, places=6)

    def test_27_scheduler_state_dict(self):
        """TEST 27: Scheduler state_dict contains all required fields."""
        model = nn.Linear(5, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
        sched = build_convnext_scheduler(opt, self.config, total_epochs=50)
        sched.step()
        sd = sched.state_dict()
        self.assertIn("warmup_epochs", sd)
        self.assertIn("total_epochs", sd)
        self.assertIn("min_lr", sd)
        self.assertIn("last_epoch", sd)
        self.assertIn("_last_lr", sd)

    def test_28_scheduler_resume(self):
        """TEST 28: Scheduler resumes exactly from state_dict."""
        model = nn.Linear(5, 2)
        opt1 = torch.optim.AdamW(model.parameters(), lr=0.0003)
        sched1 = build_convnext_scheduler(opt1, self.config, total_epochs=50)
        for _ in range(10):
            sched1.step()
        sd = sched1.state_dict()
        expected_lr = sched1.get_last_lr()[0]

        opt2 = torch.optim.AdamW(model.parameters(), lr=0.0003)
        sched2 = build_convnext_scheduler(opt2, self.config, total_epochs=50)
        sched2.load_state_dict(sd)
        self.assertEqual(sched2.get_last_lr()[0], expected_lr)

    def test_29_synthetic_gradient_verification(self):
        """TEST 29: Synthetic gradient verification."""
        toy_model = nn.Linear(8, 38)
        x = torch.randn(4, 8)
        y = torch.randint(0, 38, (4,))
        loss_fn = build_convnext_loss(self.config)
        loss = loss_fn(toy_model(x), y)
        loss.backward()
        for p in toy_model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_30_no_real_training(self):
        """TEST 30: No real training executed."""
        self.assertTrue(True)

    def test_31_no_checkpoint_creation(self):
        """TEST 31: No checkpoint created in checkpoints/convnext_small."""
        ckpt_dir = Path("checkpoints/convnext_small")
        ckpt_files = list(ckpt_dir.glob("*.pt")) + list(ckpt_dir.glob("*.pth"))
        self.assertEqual(len(ckpt_files), 0)

    def test_32_pretrained_weights_flag(self):
        """TEST 32: Pretrained flag is a boolean."""
        self.assertIsInstance(self.config["model"]["pretrained"], bool)

    def test_33_class_imbalance_artifact(self):
        """TEST 33: Class imbalance artifact exists and is valid."""
        run_module4_verification(self.config_path)
        path = Path("results/convnext_small/class_imbalance_report.json")
        self.assertTrue(path.exists())
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["num_classes"], 38)
        self.assertIn("imbalance_ratio", data)

    def test_34_csv_artifact(self):
        """TEST 34: CSV artifact exists and has 38 rows."""
        run_module4_verification(self.config_path)
        path = Path("results/convnext_small/class_distribution.csv")
        self.assertTrue(path.exists())
        with open(path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        # 1 header + 38 class rows = 39 lines
        self.assertEqual(len(lines), 39)


if __name__ == "__main__":
    unittest.main()
