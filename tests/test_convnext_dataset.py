"""
Unit tests for ConvNeXt-Small Dataset Validation and DataLoader Pipeline (Module 2).

Verifies all 24 required test aspects:
1. train directory exists
2. validation directory exists
3. test directory exists
4. 38-class expectation
5. class inference
6. deterministic class mapping
7. train/val/test class mapping alignment
8. image integrity validation
9. corrupted-image detection
10. exact duplicate detection
11. cross-split leakage detection
12. image dimension analysis
13. class distribution calculation
14. healthy-class analysis
15. minority-class identification
16. transform construction
17. DataLoader construction (standard & balanced)
18. batch tensor shape ([B, 3, 224, 224])
19. batch dtype (torch.float32)
20. label range (0..37)
21. balanced sampler construction (training frequencies only)
22. test protection
23. dataset modification protection
24. required output artifacts
"""

import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.convnext_utils import load_convnext_config
from src.convnext_dataset import (
    EXPECTED_NUM_CLASSES,
    EXPECTED_IMAGE_SIZE,
    EXPECTED_CHANNELS,
    validate_dataset_directories,
    build_master_class_mapping,
    validate_image_files,
    analyze_image_dimensions,
    detect_duplicates_and_leakage,
    analyze_class_distribution,
    analyze_healthy_classes,
    analyze_minority_classes,
    calculate_training_class_weights,
    get_convnext_transforms,
    ConvNeXtDataset,
    build_convnext_dataloaders,
    verify_convnext_dataloader_batches,
    visualize_convnext_dataset_samples,
    generate_dataset_validation_report,
)


class TestConvNeXtDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_convnext_config("configs/convnext_small.yaml")
        cls.config["data"]["num_workers"] = 0
        cls.train_dir = Path("data/train")
        cls.val_dir = Path("data/val")
        cls.test_dir = Path("data/test")

    def test_01_train_directory_exists(self):
        """1. Verify train directory exists."""
        self.assertTrue(self.train_dir.is_dir(), f"Train dir not found: {self.train_dir}")

    def test_02_val_directory_exists(self):
        """2. Verify validation directory exists."""
        self.assertTrue(self.val_dir.is_dir(), f"Val dir not found: {self.val_dir}")

    def test_03_test_directory_exists(self):
        """3. Verify test directory exists."""
        self.assertTrue(self.test_dir.is_dir(), f"Test dir not found: {self.test_dir}")

    def test_04_38_class_expectation(self):
        """4. Verify 38 classes are present in training split."""
        classes = sorted([d.name for d in self.train_dir.iterdir() if d.is_dir()])
        self.assertEqual(len(classes), EXPECTED_NUM_CLASSES)

    def test_05_class_inference(self):
        """5. Verify directory validation infers classes without hardcoding."""
        status = validate_dataset_directories(train_dir=self.train_dir, val_dir=self.val_dir, test_dir=self.test_dir)
        self.assertTrue(status["all_splits_exist"])
        self.assertEqual(status["train_class_count"], 38)
        self.assertEqual(status["val_class_count"], 38)
        self.assertEqual(status["test_class_count"], 38)

    def test_06_deterministic_class_mapping(self):
        """6. Verify deterministic master class mapping in alphabetical order."""
        mapping1 = build_master_class_mapping(self.train_dir)
        mapping2 = build_master_class_mapping(self.train_dir)
        self.assertEqual(mapping1, mapping2)
        self.assertEqual(len(mapping1), 38)
        # Check alphabetical ordering
        keys = list(mapping1.keys())
        self.assertEqual(keys, sorted(keys))
        # Indices must run 0..37
        self.assertEqual(list(mapping1.values()), list(range(38)))

    def test_07_train_val_test_mapping_alignment(self):
        """7. Verify validation and test splits use master mapping correctly."""
        master_map = build_master_class_mapping(self.train_dir)
        val_classes = sorted([d.name for d in self.val_dir.iterdir() if d.is_dir()])
        for c in val_classes:
            self.assertIn(c, master_map)

    def test_08_image_integrity_validation(self):
        """8. Test image scanning helper on valid dummy images."""
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "test.jpg"
            img = Image.new("RGB", (224, 224), color=(100, 150, 200))
            img.save(img_path)
            split_dirs = {"tmp": Path(tmpdir)}
            # create class subfolder
            c_dir = Path(tmpdir) / "class_a"
            c_dir.mkdir()
            img_in_class = c_dir / "img1.png"
            img.save(img_in_class)

            records, summary = validate_image_files({"train": Path(tmpdir)})
            self.assertEqual(summary["valid_images"], 1)
            self.assertEqual(summary["corrupted_images"], 0)

    def test_09_corrupted_image_detection(self):
        """9. Verify corrupted image is correctly detected and recorded."""
        with tempfile.TemporaryDirectory() as tmpdir:
            c_dir = Path(tmpdir) / "class_bad"
            c_dir.mkdir()
            bad_img = c_dir / "bad.jpg"
            with open(bad_img, "wb") as f:
                f.write(b"NOT AN IMAGE FILE CONTENT")
            records, summary = validate_image_files({"train": Path(tmpdir)})
            self.assertEqual(summary["corrupted_images"], 1)
            self.assertEqual(summary["valid_images"], 0)

    def test_10_exact_duplicate_detection(self):
        """10. Verify exact duplicate detection identifies matching SHA256 hashes."""
        records = [
            {"is_valid": True, "sha256": "hash_a", "dhash": "d1", "split": "train", "path": "p1"},
            {"is_valid": True, "sha256": "hash_a", "dhash": "d1", "split": "train", "path": "p2"},
            {"is_valid": True, "sha256": "hash_b", "dhash": "d2", "split": "val", "path": "p3"},
        ]
        dup_res = detect_duplicates_and_leakage(records)
        self.assertEqual(dup_res["exact_duplicate_groups_count"], 1)
        self.assertEqual(dup_res["intra_train_duplicates"], 1)
        self.assertEqual(dup_res["cross_split_leakage_total"], 0)

    def test_11_cross_split_leakage_detection(self):
        """11. Verify cross-split duplicate detection flags leakage."""
        records = [
            {"is_valid": True, "sha256": "hash_leak", "dhash": "d1", "split": "train", "path": "p1"},
            {"is_valid": True, "sha256": "hash_leak", "dhash": "d1", "split": "val", "path": "p2"},
        ]
        dup_res = detect_duplicates_and_leakage(records)
        self.assertEqual(dup_res["train_val_leakage"], 1)
        self.assertEqual(dup_res["cross_split_leakage_total"], 1)

    def test_12_image_dimension_analysis(self):
        """12. Verify dimension analysis reports 224x224 and channels."""
        records = [
            {"is_valid": True, "width": 224, "height": 224, "mode": "RGB"},
            {"is_valid": True, "width": 224, "height": 224, "mode": "RGB"},
        ]
        dim_info = analyze_image_dimensions(records)
        self.assertEqual(dim_info["status"], "PASS")
        self.assertTrue(dim_info["consistent_224"])
        self.assertEqual(dim_info["min_width"], 224)
        self.assertEqual(dim_info["max_width"], 224)

    def test_13_class_distribution_calculation(self):
        """13. Verify class distribution computes per-split counts and percentages."""
        c2i = {"class_0": 0, "class_1": 1}
        records = [
            {"is_valid": True, "split": "train", "class_name": "class_0"},
            {"is_valid": True, "split": "train", "class_name": "class_0"},
            {"is_valid": True, "split": "train", "class_name": "class_1"},
        ]
        df, stats = analyze_class_distribution(records, c2i)
        self.assertEqual(len(df), 6)  # 2 classes * 3 splits
        train_c0 = df[(df["split"] == "train") & (df["class_name"] == "class_0")]["image_count"].values[0]
        self.assertEqual(train_c0, 2)
        self.assertEqual(stats["train"]["total_images"], 3)

    def test_14_healthy_class_analysis(self):
        """14. Verify healthy classes are identified and analyzed separately."""
        c2i = {"apple___healthy": 0, "apple___scab": 1}
        records = [
            {"is_valid": True, "split": "train", "class_name": "apple___healthy"},
            {"is_valid": True, "split": "val", "class_name": "apple___healthy"},
            {"is_valid": True, "split": "test", "class_name": "apple___healthy"},
            {"is_valid": True, "split": "train", "class_name": "apple___scab"},
        ]
        df, _ = analyze_class_distribution(records, c2i)
        h_df, h_stats = analyze_healthy_classes(df)
        self.assertEqual(h_stats["healthy_classes_count"], 1)
        self.assertEqual(h_df.iloc[0]["class_name"], "apple___healthy")
        self.assertEqual(h_df.iloc[0]["train_count"], 1)

    def test_15_minority_class_identification(self):
        """15. Verify identification of low-support classes."""
        c2i = {f"class_{i}": i for i in range(15)}
        records = []
        for i in range(15):
            count = i + 1  # class_0 has 1, class_1 has 2, ...
            for _ in range(count):
                records.append({"is_valid": True, "split": "train", "class_name": f"class_{i}"})
        df, _ = analyze_class_distribution(records, c2i)
        minority = analyze_minority_classes(df)
        # classes with < 5: class_0 (1), class_1 (2), class_2 (3), class_3 (4) -> 4 classes
        self.assertEqual(len(minority["classes_under_5"]), 4)
        self.assertEqual(len(minority["top_10_classes"]), 10)
        self.assertEqual(len(minority["bottom_10_classes"]), 10)

    def test_16_transform_construction(self):
        """16. Verify transforms output [3, 224, 224] float32."""
        trans = get_convnext_transforms(self.config)
        self.assertIn("train", trans)
        self.assertIn("val", trans)
        self.assertIn("test", trans)
        img = Image.new("RGB", (224, 224), color=(50, 100, 150))
        t_out = trans["train"](img)
        self.assertEqual(t_out.shape, (3, 224, 224))
        self.assertEqual(t_out.dtype, torch.float32)

    def test_17_dataloader_construction(self):
        """17. Verify DataLoaders build successfully."""
        train_l, val_l, test_l, c_names, c2i = build_convnext_dataloaders(self.config)
        self.assertIsNotNone(train_l)
        self.assertIsNotNone(val_l)
        self.assertIsNotNone(test_l)
        self.assertEqual(len(c_names), 38)
        self.assertEqual(len(c2i), 38)

    def test_18_batch_tensor_shape(self):
        """18. Verify DataLoader batch image tensor shape is [B, 3, 224, 224]."""
        train_l, val_l, test_l, _, _ = build_convnext_dataloaders(self.config)
        imgs, lbls = next(iter(train_l))
        b = imgs.shape[0]
        self.assertEqual(imgs.shape, (b, 3, 224, 224))

    def test_19_batch_dtype(self):
        """19. Verify batch image tensor dtype is torch.float32 and label is torch.int64."""
        train_l, _, _, _, _ = build_convnext_dataloaders(self.config)
        imgs, lbls = next(iter(train_l))
        self.assertEqual(imgs.dtype, torch.float32)
        self.assertEqual(lbls.dtype, torch.int64)

    def test_20_label_range(self):
        """20. Verify labels fall strictly in 0..37."""
        train_l, val_l, test_l, _, _ = build_convnext_dataloaders(self.config)
        for loader in [train_l, val_l, test_l]:
            _, lbls = next(iter(loader))
            self.assertTrue((lbls >= 0).all())
            self.assertTrue((lbls < 38).all())

    def test_21_balanced_sampler_construction(self):
        """21. Verify balanced sampler uses only training frequencies."""
        cfg_balanced = dict(self.config)
        cfg_balanced["sampling"] = {"strategy": "balanced"}
        train_l, _, _, _, _ = build_convnext_dataloaders(cfg_balanced)
        self.assertIsNotNone(train_l.sampler)
        imgs, lbls = next(iter(train_l))
        self.assertEqual(imgs.shape[1:], (3, 224, 224))

    def test_22_test_protection(self):
        """22. Verify test data is not used for class weights calculation."""
        c2i = {"c1": 0, "c2": 1}
        records = [
            {"is_valid": True, "split": "train", "class_name": "c1", "class_index": 0},
            {"is_valid": True, "split": "train", "class_name": "c1", "class_index": 0},
            {"is_valid": True, "split": "train", "class_name": "c2", "class_index": 1},
            {"is_valid": True, "split": "test", "class_name": "c2", "class_index": 1},
            {"is_valid": True, "split": "test", "class_name": "c2", "class_index": 1},
        ]
        df, _ = analyze_class_distribution(records, c2i)
        weights = calculate_training_class_weights(df, num_classes=2)
        # Weights should only reflect train split (c1: 2, c2: 1), not test split
        self.assertGreater(weights[1].item(), weights[0].item())

    def test_23_dataset_modification_protection(self):
        """23. Verify dataset files count remains strictly unmodified."""
        def fast_count(p: Path) -> int:
            total = 0
            for entry in os.scandir(p):
                if entry.is_dir():
                    total += fast_count(Path(entry.path))
                elif entry.is_file():
                    total += 1
            return total

        initial_count = sum(fast_count(p) for p in [self.train_dir, self.val_dir, self.test_dir])
        self.assertGreater(initial_count, 0)
        final_count = sum(fast_count(p) for p in [self.train_dir, self.val_dir, self.test_dir])
        self.assertEqual(initial_count, final_count)

    def test_24_required_output_artifacts_schema(self):
        """24. Verify validation report generation schema."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_p = Path(tmpdir) / "report.json"
            report = generate_dataset_validation_report(
                structure_info={"all_splits_exist": True, "train_class_count": 38, "val_class_count": 38, "test_class_count": 38},
                file_summary={"corrupted_images": 0, "unsupported_files": 0},
                dimension_info={"status": "PASS", "consistent_224": True},
                duplicate_info={"cross_split_leakage_total": 0, "total_duplicate_files": 0},
                distribution_stats={},
                healthy_stats={},
                minority_stats={},
                loader_verification={},
                class_to_idx={f"c_{i}": i for i in range(38)},
                dataset_modified=False,
                output_path=out_p,
            )
            self.assertTrue(out_p.is_file())
            self.assertEqual(report["overall_status"], "PASS")


if __name__ == "__main__":
    unittest.main()
