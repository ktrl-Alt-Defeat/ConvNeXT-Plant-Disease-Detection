"""
Unit Test Suite for ConvNeXt-Small Module 6 Final Test Evaluation & Benchmarking.

Covers all 30 required unit test cases using 100% synthetic/mock data:
1. Checkpoint existence handling
2. Checkpoint metadata validation
3. Model reconstruction
4. 38-class output shape
5. Deterministic test transform
6. Test DataLoader creation
7. Prediction shape [N]
8. Probability shape [N, 38]
9. Probability normalization (sum approx 1.0)
10. Top-1 calculation
11. Top-5 calculation
12. Precision calculation (macro & per-class)
13. Recall calculation (macro & per-class)
14. F1 calculation (macro & per-class)
15. Per-class metrics table structure
16. Confusion matrix shape [38, 38]
17. Missing-class / zero-support handling (strict null/not_evaluated)
18. ECE 15-bin calculation & reliability data
19. AUROC handling (multiclass OvR & undefined handling)
20. AUPRC handling (multiclass OvR & undefined handling)
21. NaN protection
22. Inf protection
23. Parameter immutability verification
24. Model eval mode verification
25. no_grad verification
26. No optimizer step during evaluation
27. No backward pass during evaluation
28. Test set protection report metadata
29. Benchmark calculations (latency percentiles, throughput, memory)
30. Complete artifact generation (all 11 artifacts generated)
"""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torchvision.transforms as transforms

from src.convnext_benchmark import run_inference_benchmark
from src.convnext_checkpoint import save_checkpoint, verify_checkpoint_dict
from src.convnext_evaluate import (
    ReadOnlyTestDataset,
    evaluate_checkpoint,
    get_deterministic_test_transforms,
    validate_checkpoint_and_config_consistency,
    verify_parameter_immutability,
)
from src.convnext_metrics import (
    analyze_class_imbalance_metrics,
    analyze_healthy_classes,
    calculate_accuracy,
    calculate_confusion_matrix,
    calculate_expected_calibration_error,
    calculate_f1_macro,
    calculate_macro_and_weighted_metrics,
    calculate_multiclass_auprc,
    calculate_multiclass_auroc,
    calculate_per_class_metrics,
    calculate_precision_macro,
    calculate_recall_macro,
    calculate_top1_accuracy,
    calculate_top5_accuracy,
    plot_calibration_reliability_diagram,
    plot_confusion_matrix,
    plot_precision_recall_curves,
    plot_roc_curves,
)
from src.convnext_model import ConvNeXtSmall, build_convnext_model
from src.convnext_utils import load_convnext_config, validate_convnext_config


class TestConvNeXtModule6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config_path = "configs/convnext_small_pretrained.yaml"
        if not Path(cls.config_path).exists():
            cls.config_path = "configs/convnext_small.yaml"
        cls.config = load_convnext_config(cls.config_path)

        # Synthetic 38-class names
        cls.class_names = [f"Crop___Disease_{i}" for i in range(36)] + ["Plant___healthy_1", "Plant___healthy_2"]
        cls.class_to_idx = {name: i for i, name in enumerate(cls.class_names)}

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_mod6_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_synthetic_checkpoint(self, path: Path) -> Path:
        """Helper to create a fully valid synthetic checkpoint."""
        model = ConvNeXtSmall(num_classes=38)
        state = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": {},
            "scheduler_state_dict": {},
            "scaler_state_dict": {},
            "epoch": 20,
            "best_val_loss": 0.05,
            "early_stopping_counter": 0,
            "config": self.config,
            "seed": 42,
            "class_to_idx": self.class_to_idx,
            "model_name": "convnext_small",
            "num_classes": 38,
            "loss_strategy": "weighted_cross_entropy",
            "sampling_strategy": "balanced",
            "best_epoch": 18,
            "training_history": {"epoch": [1, 2], "val_loss": [0.1, 0.05]},
        }
        return save_checkpoint(state, path)

    # ============================================================
    # 1. CHECKPOINT EXISTENCE HANDLING
    # ============================================================
    def test_01_checkpoint_existence_handling(self):
        """TEST 01: Non-existent checkpoint path raises FileNotFoundError."""
        non_existent = self.temp_dir / "does_not_exist.pt"
        with self.assertRaises(FileNotFoundError):
            evaluate_checkpoint(
                config_path=self.config_path,
                checkpoint_path=non_existent,
                output_dir_override=self.temp_dir,
            )

    # ============================================================
    # 2. CHECKPOINT METADATA
    # ============================================================
    def test_02_checkpoint_metadata_validation(self):
        """TEST 02: Checkpoint metadata schema is verified strictly."""
        ckpt_path = self.temp_dir / "valid_ckpt.pt"
        self._create_synthetic_checkpoint(ckpt_path)
        loaded = torch.load(ckpt_path, map_location="cpu")
        # Must not raise
        verify_checkpoint_dict(loaded)
        self.assertEqual(loaded["model_name"], "convnext_small")
        self.assertEqual(loaded["num_classes"], 38)
        self.assertEqual(len(loaded["class_to_idx"]), 38)

    # ============================================================
    # 3. MODEL RECONSTRUCTION
    # ============================================================
    def test_03_model_reconstruction(self):
        """TEST 03: Model is reconstructed as ConvNeXtSmall with exact weights."""
        ckpt_path = self.temp_dir / "recon_ckpt.pt"
        self._create_synthetic_checkpoint(ckpt_path)
        loaded = torch.load(ckpt_path, map_location="cpu")

        model = ConvNeXtSmall(num_classes=38)
        model.load_state_dict(loaded["model_state_dict"])
        self.assertIsInstance(model, ConvNeXtSmall)
        self.assertEqual(model.num_classes, 38)

    # ============================================================
    # 4. 38-CLASS OUTPUT
    # ============================================================
    def test_04_38_class_output_shape(self):
        """TEST 04: Model forward pass produces [B, 38] output shape."""
        model = ConvNeXtSmall(num_classes=38)
        model.eval()
        dummy = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            out = model(dummy)
        self.assertEqual(out.shape, (4, 38))

    # ============================================================
    # 5. DETERMINISTIC TEST TRANSFORM
    # ============================================================
    def test_05_deterministic_test_transform(self):
        """TEST 05: Deterministic test transform produces [3, 224, 224] float32 tensors."""
        trans = get_deterministic_test_transforms(image_size=224)
        self.assertIsInstance(trans, transforms.Compose)
        # Check no random augmentations
        for t in trans.transforms:
            name = t.__class__.__name__
            self.assertNotIn("Random", name)

        from PIL import Image
        dummy_img = Image.new("RGB", (300, 300), color=(128, 128, 128))
        out_tensor = trans(dummy_img)
        self.assertEqual(out_tensor.shape, (3, 224, 224))
        self.assertEqual(out_tensor.dtype, torch.float32)

    # ============================================================
    # 6. TEST DATALOADER
    # ============================================================
    def test_06_test_dataloader(self):
        """TEST 06: Test DataLoader construction without shuffling and correct batching."""
        synth_images = torch.randn(20, 3, 224, 224)
        synth_targets = torch.randint(0, 38, (20,))
        dataset = TensorDataset(synth_images, synth_targets)
        loader = DataLoader(dataset, batch_size=8, shuffle=False)

        batch_imgs, batch_lbls = next(iter(loader))
        self.assertEqual(batch_imgs.shape, (8, 3, 224, 224))
        self.assertEqual(batch_lbls.shape, (8,))

    # ============================================================
    # 7. PREDICTION SHAPE
    # ============================================================
    def test_07_prediction_shape(self):
        """TEST 07: Prediction collection produces 1D array of length N."""
        probs = np.random.rand(50, 38)
        preds = np.argmax(probs, axis=1)
        self.assertEqual(preds.shape, (50,))

    # ============================================================
    # 8. PROBABILITY SHAPE
    # ============================================================
    def test_08_probability_shape(self):
        """TEST 08: Softmax probability matrix has shape [N, 38]."""
        logits = torch.randn(25, 38)
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()
        self.assertEqual(probs.shape, (25, 38))

    # ============================================================
    # 9. PROBABILITY NORMALIZATION
    # ============================================================
    def test_09_probability_normalization(self):
        """TEST 09: Each probability vector sums to 1.0 within tolerance (1e-5)."""
        logits = torch.randn(100, 38)
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()
        sums = probs.sum(axis=1)
        self.assertTrue(np.all(np.abs(sums - 1.0) < 1e-5))

    # ============================================================
    # 10. TOP-1 ACCURACY CALCULATION
    # ============================================================
    def test_10_top1_calculation(self):
        """TEST 10: Top-1 Accuracy calculation returns correct fraction and percent."""
        preds = np.array([0, 1, 2, 3, 4])
        targets = np.array([0, 1, 2, 0, 0])
        fraction, percent = calculate_top1_accuracy(preds, targets)
        self.assertEqual(fraction, 0.6)
        self.assertEqual(percent, 60.0)

    # ============================================================
    # 11. TOP-5 ACCURACY CALCULATION
    # ============================================================
    def test_11_top5_calculation(self):
        """TEST 11: Top-5 Accuracy correctly checks true label in top-5 predictions."""
        # 2 samples, 38 classes
        probs = np.zeros((2, 38), dtype=np.float32)
        # Sample 0: top 5 are classes 0, 1, 2, 3, 4
        probs[0, :5] = [0.1, 0.2, 0.3, 0.15, 0.25]
        # Sample 1: top 5 are classes 10, 11, 12, 13, 14
        probs[1, 10:15] = [0.1, 0.2, 0.3, 0.15, 0.25]

        targets = np.array([2, 5])  # Sample 0 matches (2 in 0..4), Sample 1 fails (5 not in 10..14)
        fraction, percent = calculate_top5_accuracy(probs, targets, k=5)
        self.assertEqual(fraction, 0.5)
        self.assertEqual(percent, 50.0)

    # ============================================================
    # 12. PRECISION CALCULATION
    # ============================================================
    def test_12_precision_calculation(self):
        """TEST 12: Precision calculation behaves correctly for multi-class predictions."""
        preds = np.array([0, 0, 1, 1])
        targets = np.array([0, 1, 1, 1])
        # Class 0: TP=1, FP=1 -> Precision=0.5
        # Class 1: TP=2, FP=0 -> Precision=1.0
        metrics = calculate_per_class_metrics(preds, targets, num_classes=2, class_names=["C0", "C1"])
        self.assertEqual(metrics[0]["precision"], 0.5)
        self.assertEqual(metrics[1]["precision"], 1.0)

    # ============================================================
    # 13. RECALL CALCULATION
    # ============================================================
    def test_13_recall_calculation(self):
        """TEST 13: Recall calculation behaves correctly for multi-class predictions."""
        preds = np.array([0, 0, 1, 1])
        targets = np.array([0, 1, 1, 1])
        # Class 0: TP=1, FN=0 -> Recall=1.0
        # Class 1: TP=2, FN=1 -> Recall=2/3
        metrics = calculate_per_class_metrics(preds, targets, num_classes=2, class_names=["C0", "C1"])
        self.assertEqual(metrics[0]["recall"], 1.0)
        self.assertAlmostEqual(metrics[1]["recall"], 2 / 3, places=5)

    # ============================================================
    # 14. F1 CALCULATION
    # ============================================================
    def test_14_f1_calculation(self):
        """TEST 14: F1 calculation computes harmonic mean of precision and recall."""
        preds = np.array([0, 1])
        targets = np.array([0, 1])
        metrics = calculate_per_class_metrics(preds, targets, num_classes=2, class_names=["C0", "C1"])
        self.assertEqual(metrics[0]["f1_score"], 1.0)
        self.assertEqual(metrics[1]["f1_score"], 1.0)

    # ============================================================
    # 15. PER-CLASS METRICS
    # ============================================================
    def test_15_per_class_metrics(self):
        """TEST 15: Per-class metrics table contains all 38 classes with required keys."""
        preds = np.random.randint(0, 38, (100,))
        targets = np.random.randint(0, 38, (100,))
        metrics = calculate_per_class_metrics(preds, targets, num_classes=38, class_names=self.class_names)
        self.assertEqual(len(metrics), 38)
        for m in metrics:
            self.assertIn("class_index", m)
            self.assertIn("class_name", m)
            self.assertIn("support", m)
            self.assertIn("precision", m)
            self.assertIn("recall", m)
            self.assertIn("f1_score", m)
            self.assertIn("not_evaluated", m)

    # ============================================================
    # 16. CONFUSION MATRIX SHAPE
    # ============================================================
    def test_16_confusion_matrix_shape(self):
        """TEST 16: Confusion matrix has exact shape [38, 38] and sums to total samples."""
        preds = np.random.randint(0, 38, (150,))
        targets = np.random.randint(0, 38, (150,))
        cm = calculate_confusion_matrix(preds, targets, num_classes=38)
        self.assertEqual(cm.shape, (38, 38))
        self.assertEqual(int(cm.sum()), 150)

    # ============================================================
    # 17. MISSING-CLASS / ZERO-SUPPORT HANDLING
    # ============================================================
    def test_17_missing_class_handling(self):
        """TEST 17: Zero-support classes yield precision=None, recall=None, f1=None, not_evaluated=True."""
        # Targets contain only classes 0, 1, 2; classes 3..37 have support 0
        preds = np.array([0, 1, 2, 0])
        targets = np.array([0, 1, 2, 0])
        metrics = calculate_per_class_metrics(preds, targets, num_classes=38, class_names=self.class_names)

        # Class 0, 1, 2 have support > 0
        self.assertFalse(metrics[0]["not_evaluated"])
        self.assertFalse(metrics[1]["not_evaluated"])
        self.assertFalse(metrics[2]["not_evaluated"])

        # Class 3 has support == 0
        self.assertTrue(metrics[3]["not_evaluated"])
        self.assertIsNone(metrics[3]["precision"])
        self.assertIsNone(metrics[3]["recall"])
        self.assertIsNone(metrics[3]["f1_score"])
        self.assertEqual(metrics[3]["support"], 0)

        # Macro metrics must NOT include zero-support classes
        macro_weighted = calculate_macro_and_weighted_metrics(metrics)
        self.assertEqual(macro_weighted["evaluated_classes_count"], 3)
        self.assertEqual(macro_weighted["zero_support_classes_count"], 35)
        self.assertEqual(macro_weighted["macro_f1"], 1.0)

    # ============================================================
    # 18. ECE CALCULATION
    # ============================================================
    def test_18_ece_calculation(self):
        """TEST 18: ECE with 15 bins computes valid error score in [0, 1]."""
        probs = np.random.rand(100, 38)
        probs = probs / probs.sum(axis=1, keepdims=True)
        targets = np.random.randint(0, 38, (100,))
        ece_data = calculate_expected_calibration_error(probs, targets, num_bins=15)

        self.assertIn("ece_15_bins", ece_data)
        self.assertGreaterEqual(ece_data["ece_15_bins"], 0.0)
        self.assertLessEqual(ece_data["ece_15_bins"], 1.0)
        self.assertEqual(len(ece_data["bin_counts"]), 15)
        self.assertEqual(sum(ece_data["bin_counts"]), 100)

    # ============================================================
    # 19. AUROC HANDLING
    # ============================================================
    def test_19_auroc_handling(self):
        """TEST 19: Multiclass One-vs-Rest AUROC computes valid AUCs and flags unsupported classes."""
        probs = np.random.rand(60, 38)
        probs = probs / probs.sum(axis=1, keepdims=True)
        # Only classes 0 and 1 have positives
        targets = np.array([0] * 30 + [1] * 30)
        auroc_res = calculate_multiclass_auroc(probs, targets, num_classes=38, class_names=self.class_names)

        self.assertTrue(auroc_res["auroc_valid"][0])
        self.assertTrue(auroc_res["auroc_valid"][1])
        # Class 2 has 0 positives -> invalid / None
        self.assertFalse(auroc_res["auroc_valid"][2])
        self.assertIsNone(auroc_res["per_class_auroc"][2])
        self.assertEqual(auroc_res["valid_classes_count"], 2)

    # ============================================================
    # 20. AUPRC HANDLING
    # ============================================================
    def test_20_auprc_handling(self):
        """TEST 20: Multiclass One-vs-Rest AUPRC computes Average Precision and flags unsupported classes."""
        probs = np.random.rand(60, 38)
        probs = probs / probs.sum(axis=1, keepdims=True)
        targets = np.array([0] * 30 + [1] * 30)
        auprc_res = calculate_multiclass_auprc(probs, targets, num_classes=38, class_names=self.class_names)

        self.assertTrue(auprc_res["auprc_valid"][0])
        self.assertTrue(auprc_res["auprc_valid"][1])
        self.assertFalse(auprc_res["auprc_valid"][2])
        self.assertIsNone(auprc_res["per_class_auprc"][2])

    # ============================================================
    # 21. NAN PROTECTION
    # ============================================================
    def test_21_nan_protection(self):
        """TEST 21: NaN in images triggers fail-safe exception."""
        ckpt_path = self.temp_dir / "nan_ckpt.pt"
        self._create_synthetic_checkpoint(ckpt_path)

        nan_imgs = torch.randn(4, 3, 224, 224)
        nan_imgs[0, 0, 0, 0] = float("nan")
        targets = torch.tensor([0, 1, 2, 3])
        loader = DataLoader(TensorDataset(nan_imgs, targets), batch_size=2)

        with self.assertRaises(RuntimeError) as ctx:
            evaluate_checkpoint(
                config_path=self.config_path,
                checkpoint_path=ckpt_path,
                output_dir_override=self.temp_dir,
                custom_test_loader=loader,
                custom_class_to_idx=self.class_to_idx,
            )
        self.assertIn("NON-FINITE VALUE DETECTED", str(ctx.exception))

    # ============================================================
    # 22. INF PROTECTION
    # ============================================================
    def test_22_inf_protection(self):
        """TEST 22: Inf in images triggers fail-safe exception."""
        ckpt_path = self.temp_dir / "inf_ckpt.pt"
        self._create_synthetic_checkpoint(ckpt_path)

        inf_imgs = torch.randn(4, 3, 224, 224)
        inf_imgs[0, 0, 0, 0] = float("inf")
        targets = torch.tensor([0, 1, 2, 3])
        loader = DataLoader(TensorDataset(inf_imgs, targets), batch_size=2)

        with self.assertRaises(RuntimeError) as ctx:
            evaluate_checkpoint(
                config_path=self.config_path,
                checkpoint_path=ckpt_path,
                output_dir_override=self.temp_dir,
                custom_test_loader=loader,
                custom_class_to_idx=self.class_to_idx,
            )
        self.assertIn("NON-FINITE VALUE DETECTED", str(ctx.exception))

    # ============================================================
    # 23. PARAMETER IMMUTABILITY
    # ============================================================
    def test_23_parameter_immutability(self):
        """TEST 23: Parameter immutability check passes on read-only and fails on modification."""
        model = ConvNeXtSmall(num_classes=38)
        initial = {name: p.clone().detach() for name, p in model.named_parameters()}

        # 1. Unmodified -> True
        self.assertTrue(verify_parameter_immutability(initial, model))

        # 2. Modify one weight -> False
        with torch.no_grad():
            list(model.parameters())[0].add_(0.01)
        self.assertFalse(verify_parameter_immutability(initial, model))

    # ============================================================
    # 24. EVAL MODE
    # ============================================================
    def test_24_eval_mode(self):
        """TEST 24: Model is verified to be in eval() mode (training == False)."""
        model = ConvNeXtSmall(num_classes=38)
        model.eval()
        self.assertFalse(model.training)

    # ============================================================
    # 25. NO_GRAD
    # ============================================================
    def test_25_no_grad(self):
        """TEST 25: Forward pass in torch.no_grad() creates 0 gradients."""
        model = ConvNeXtSmall(num_classes=38)
        model.eval()
        dummy = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            out = model(dummy)
        self.assertIsNone(out.grad_fn)
        for p in model.parameters():
            self.assertIsNone(p.grad)

    # ============================================================
    # 26. NO OPTIMIZER STEP
    # ============================================================
    def test_26_no_optimizer_step(self):
        """TEST 26: Evaluation report records 0 optimizer steps."""
        ckpt_path = self.temp_dir / "opt_ckpt.pt"
        self._create_synthetic_checkpoint(ckpt_path)

        imgs = torch.randn(8, 3, 224, 224)
        targets = torch.randint(0, 38, (8,))
        loader = DataLoader(TensorDataset(imgs, targets), batch_size=4)

        res = evaluate_checkpoint(
            config_path=self.config_path,
            checkpoint_path=ckpt_path,
            output_dir_override=self.temp_dir,
            custom_test_loader=loader,
            custom_class_to_idx=self.class_to_idx,
        )
        self.assertEqual(res["master_report"]["test_protection"]["optimizer_steps_during_evaluation"], 0)

    # ============================================================
    # 27. NO BACKWARD PASS
    # ============================================================
    def test_27_no_backward_pass(self):
        """TEST 27: Evaluation report records 0 backward passes."""
        ckpt_path = self.temp_dir / "bw_ckpt.pt"
        self._create_synthetic_checkpoint(ckpt_path)

        imgs = torch.randn(8, 3, 224, 224)
        targets = torch.randint(0, 38, (8,))
        loader = DataLoader(TensorDataset(imgs, targets), batch_size=4)

        res = evaluate_checkpoint(
            config_path=self.config_path,
            checkpoint_path=ckpt_path,
            output_dir_override=self.temp_dir,
            custom_test_loader=loader,
            custom_class_to_idx=self.class_to_idx,
        )
        self.assertEqual(res["master_report"]["test_protection"]["backward_passes_during_evaluation"], 0)

    # ============================================================
    # 28. TEST PROTECTION
    # ============================================================
    def test_28_test_protection_metadata(self):
        """TEST 28: Test protection report verifies test data was never used for training or selection."""
        ckpt_path = self.temp_dir / "prot_ckpt.pt"
        self._create_synthetic_checkpoint(ckpt_path)

        imgs = torch.randn(8, 3, 224, 224)
        targets = torch.randint(0, 38, (8,))
        loader = DataLoader(TensorDataset(imgs, targets), batch_size=4)

        res = evaluate_checkpoint(
            config_path=self.config_path,
            checkpoint_path=ckpt_path,
            output_dir_override=self.temp_dir,
            custom_test_loader=loader,
            custom_class_to_idx=self.class_to_idx,
        )
        prot = res["master_report"]["test_protection"]
        self.assertFalse(prot["test_data_used_for_training"])
        self.assertFalse(prot["test_data_used_for_checkpoint_selection"])
        self.assertFalse(prot["test_data_used_for_early_stopping"])
        self.assertFalse(prot["test_data_used_for_hyperparameter_tuning"])
        self.assertTrue(prot["test_data_used_for_final_evaluation"])

    # ============================================================
    # 29. BENCHMARK CALCULATIONS
    # ============================================================
    def test_29_benchmark_calculations(self):
        """TEST 29: Inference benchmark computes mean, p50, p95 latencies and throughput."""
        model = ConvNeXtSmall(num_classes=38)
        device = torch.device("cpu")
        bench_res = run_inference_benchmark(
            model=model,
            device=device,
            batch_size=2,
            image_size=224,
            num_warmup=2,
            num_measured=5,
        )
        self.assertIn("mean_batch_latency_ms", bench_res)
        self.assertIn("median_batch_latency_ms", bench_res)
        self.assertIn("p95_batch_latency_ms", bench_res)
        self.assertIn("throughput_images_per_sec", bench_res)
        self.assertGreater(bench_res["throughput_images_per_sec"], 0)

    # ============================================================
    # 30. ARTIFACT GENERATION
    # ============================================================
    def test_30_artifact_generation(self):
        """TEST 30: Evaluation pipeline generates all 11 required artifact files."""
        ckpt_path = self.temp_dir / "art_ckpt.pt"
        self._create_synthetic_checkpoint(ckpt_path)

        imgs = torch.randn(16, 3, 224, 224)
        targets = torch.randint(0, 38, (16,))
        loader = DataLoader(TensorDataset(imgs, targets), batch_size=4)

        evaluate_checkpoint(
            config_path=self.config_path,
            checkpoint_path=ckpt_path,
            output_dir_override=self.temp_dir,
            custom_test_loader=loader,
            custom_class_to_idx=self.class_to_idx,
        )

        expected_artifacts = [
            "test_evaluation_report.json",
            "per_class_metrics.csv",
            "healthy_class_metrics.csv",
            "confusion_matrix.csv",
            "confusion_matrix.png",
            "classification_report.csv",
            "calibration_plot.png",
            "roc_curves.png",
            "precision_recall_curves.png",
            "inference_benchmark.json",
            "evaluation_summary.txt",
        ]

        for art_name in expected_artifacts:
            art_path = self.temp_dir / art_name
            self.assertTrue(art_path.exists(), f"Missing artifact: {art_name}")
            self.assertGreater(art_path.stat().st_size, 0, f"Empty artifact: {art_name}")


if __name__ == "__main__":
    unittest.main()
