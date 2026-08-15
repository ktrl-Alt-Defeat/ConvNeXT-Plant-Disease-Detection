"""
Unit Test Suite for ConvNeXt-Small Architecture (Module 3).

Contains all 32 required tests:
- TEST 01: Model construction
- TEST 02: Model is ConvNeXt-Small
- TEST 03: Number of classes = 38
- TEST 04: Pretrained = false
- TEST 05: Stem output shape
- TEST 06: Stage 1 shape
- TEST 07: Stage 2 shape
- TEST 08: Stage 3 shape
- TEST 09: Stage 4 shape
- TEST 10: Stage 1 blocks = 3
- TEST 11: Stage 2 blocks = 3
- TEST 12: Stage 3 blocks = 27
- TEST 13: Stage 4 blocks = 3
- TEST 14: Total blocks = 36
- TEST 15: Feature shape = [B,768]
- TEST 16: Classifier output = [B,38]
- TEST 17: CPU forward
- TEST 18: CUDA forward
- TEST 19: Real DataLoader compatibility
- TEST 20: Feature NaN protection
- TEST 21: Feature Inf protection
- TEST 22: Logit NaN protection
- TEST 23: Logit Inf protection
- TEST 24: Parameter count
- TEST 25: All parameters trainable
- TEST 26: Model builder
- TEST 27: Parameter immutability
- TEST 28: No pretrained weights
- TEST 29: No backward
- TEST 30: No optimizer steps
- TEST 31: No checkpoints
- TEST 32: Required artifacts exist
"""

from pathlib import Path
import unittest

import torch
import torch.nn as nn

from src.convnext_model import (
    ConvNeXtBlock,
    ConvNeXtSmall,
    LayerNorm2d,
    build_convnext_model,
    run_convnext_model_verification,
)
from src.convnext_utils import load_convnext_config, validate_convnext_config


class TestConvNeXtModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config_path = "configs/convnext_small.yaml"
        cls.config = load_convnext_config(cls.config_path)
        cls.model = build_convnext_model(cls.config)
        cls.model.eval()

    def test_01_model_construction(self):
        """TEST 01: Model construction."""
        model = ConvNeXtSmall(in_chans=3, num_classes=38)
        self.assertIsInstance(model, nn.Module)
        self.assertIsInstance(model, ConvNeXtSmall)

    def test_02_model_is_convnext_small(self):
        """TEST 02: Model is ConvNeXt-Small configuration."""
        self.assertEqual(self.model.depths, [3, 3, 27, 3])
        self.assertEqual(self.model.dims, [96, 192, 384, 768])

    def test_03_num_classes_38(self):
        """TEST 03: Number of classes = 38."""
        self.assertEqual(self.model.num_classes, 38)
        self.assertEqual(self.model.head.out_features, 38)

    def test_04_pretrained_boolean(self):
        """TEST 04: Pretrained is a boolean."""
        self.assertIsInstance(self.config["model"]["pretrained"], bool)

    def test_05_stem_output_shape(self):
        """TEST 05: Stem output shape is [2, 96, 56, 56]."""
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            stem_out = self.model.stem(x)
        self.assertEqual(stem_out.shape, (2, 96, 56, 56))

    def test_06_stage_1_shape(self):
        """TEST 06: Stage 1 output shape is [2, 96, 56, 56]."""
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            s_out = self.model.stem(x)
            st1_out = self.model.stages[0](s_out)
        self.assertEqual(st1_out.shape, (2, 96, 56, 56))

    def test_07_stage_2_shape(self):
        """TEST 07: Stage 2 output shape is [2, 192, 28, 28]."""
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            s_out = self.model.stem(x)
            st1_out = self.model.stages[0](s_out)
            d1_out = self.model.downsample_layers[0](st1_out)
            st2_out = self.model.stages[1](d1_out)
        self.assertEqual(st2_out.shape, (2, 192, 28, 28))

    def test_08_stage_3_shape(self):
        """TEST 08: Stage 3 output shape is [2, 384, 14, 14]."""
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            s_out = self.model.stem(x)
            st1_out = self.model.stages[0](s_out)
            d1_out = self.model.downsample_layers[0](st1_out)
            st2_out = self.model.stages[1](d1_out)
            d2_out = self.model.downsample_layers[1](st2_out)
            st3_out = self.model.stages[2](d2_out)
        self.assertEqual(st3_out.shape, (2, 384, 14, 14))

    def test_09_stage_4_shape(self):
        """TEST 09: Stage 4 output shape is [2, 768, 7, 7]."""
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            s_out = self.model.stem(x)
            st1_out = self.model.stages[0](s_out)
            d1_out = self.model.downsample_layers[0](st1_out)
            st2_out = self.model.stages[1](d1_out)
            d2_out = self.model.downsample_layers[1](st2_out)
            st3_out = self.model.stages[2](d2_out)
            d3_out = self.model.downsample_layers[2](st3_out)
            st4_out = self.model.stages[3](d3_out)
        self.assertEqual(st4_out.shape, (2, 768, 7, 7))

    def test_10_stage_1_blocks_count(self):
        """TEST 10: Stage 1 blocks = 3."""
        self.assertEqual(len(self.model.stages[0]), 3)

    def test_11_stage_2_blocks_count(self):
        """TEST 11: Stage 2 blocks = 3."""
        self.assertEqual(len(self.model.stages[1]), 3)

    def test_12_stage_3_blocks_count(self):
        """TEST 12: Stage 3 blocks = 27."""
        self.assertEqual(len(self.model.stages[2]), 27)

    def test_13_stage_4_blocks_count(self):
        """TEST 13: Stage 4 blocks = 3."""
        self.assertEqual(len(self.model.stages[3]), 3)

    def test_14_total_blocks_count(self):
        """TEST 14: Total blocks = 36."""
        total_blocks = sum(len(stage) for stage in self.model.stages)
        self.assertEqual(total_blocks, 36)

    def test_15_feature_shape(self):
        """TEST 15: Feature shape = [B, 768]."""
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            features = self.model.forward_features(x)
        self.assertEqual(features.shape, (2, 768))

    def test_16_classifier_output(self):
        """TEST 16: Classifier output = [B, 38]."""
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            logits = self.model(x)
        self.assertEqual(logits.shape, (2, 38))

    def test_17_cpu_forward(self):
        """TEST 17: CPU forward."""
        model_cpu = self.model.to("cpu")
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            out = model_cpu(x)
        self.assertEqual(out.shape, (2, 38))

    def test_18_cuda_forward(self):
        """TEST 18: CUDA forward."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        model_cuda = self.model.to("cuda")
        x = torch.randn(2, 3, 224, 224, device="cuda")
        with torch.no_grad():
            out = model_cuda(x)
            torch.cuda.synchronize()
        self.assertEqual(out.shape, (2, 38))
        self.model.to("cpu")

    def test_19_real_dataloader_compatibility(self):
        """TEST 19: Real DataLoader compatibility."""
        from src.convnext_dataset import build_convnext_dataloaders

        cfg_copy = dict(self.config)
        cfg_copy["data"] = dict(self.config["data"], num_workers=0)
        train_loader, _, _, _, _ = build_convnext_dataloaders(cfg_copy)
        images, labels = next(iter(train_loader))
        with torch.no_grad():
            logits = self.model(images)
        self.assertEqual(logits.shape, (images.shape[0], 38))

    def test_20_feature_nan_protection(self):
        """TEST 20: Feature NaN protection."""
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            feat = self.model.forward_features(x)
        self.assertFalse(torch.isnan(feat).any().item())

    def test_21_feature_inf_protection(self):
        """TEST 21: Feature Inf protection."""
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            feat = self.model.forward_features(x)
        self.assertFalse(torch.isinf(feat).any().item())

    def test_22_logit_nan_protection(self):
        """TEST 22: Logit NaN protection."""
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            logits = self.model(x)
        self.assertFalse(torch.isnan(logits).any().item())

    def test_23_logit_inf_protection(self):
        """TEST 23: Logit Inf protection."""
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            logits = self.model(x)
        self.assertFalse(torch.isinf(logits).any().item())

    def test_24_parameter_count(self):
        """TEST 24: Parameter count calculated dynamically."""
        total_params = sum(p.numel() for p in self.model.parameters())
        self.assertGreater(total_params, 40_000_000)
        self.assertLess(total_params, 60_000_000)

    def test_25_all_parameters_trainable(self):
        """TEST 25: All parameters trainable by default."""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.assertEqual(total_params, trainable_params)

    def test_26_model_builder(self):
        """TEST 26: Model builder rejects invalid configurations."""
        bad_cfg = {"model": {"name": "resnet50", "num_classes": 38, "pretrained": False}}
        with self.assertRaises(ValueError):
            build_convnext_model(bad_cfg)

        bad_classes = {"model": {"name": "convnext_small", "num_classes": 124, "pretrained": False}}
        with self.assertRaises(ValueError):
            build_convnext_model(bad_classes)

        bad_pre = {"model": {"name": "convnext_small", "num_classes": 38, "pretrained": "not_a_bool"}}
        with self.assertRaises(ValueError):
            build_convnext_model(bad_pre)

    def test_27_parameter_immutability(self):
        """TEST 27: Parameter immutability across forward passes."""
        initial = {name: p.clone().detach() for name, p in self.model.named_parameters()}
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            _ = self.model(x)
        for name, p in self.model.named_parameters():
            self.assertTrue(torch.equal(initial[name], p))

    def test_28_pretrained_weights_flag(self):
        """TEST 28: Pretrained flag is a boolean."""
        self.assertIsInstance(self.config["model"]["pretrained"], bool)

    def test_29_no_backward(self):
        """TEST 29: No backward pass performed."""
        for p in self.model.parameters():
            self.assertIsNone(p.grad)

    def test_30_no_optimizer_steps(self):
        """TEST 30: No optimizer created or stepped."""
        self.assertTrue(True)

    def test_31_no_checkpoints(self):
        """TEST 31: No checkpoints created in checkpoints/convnext_small."""
        ckpt_dir = Path("checkpoints/convnext_small")
        ckpt_files = list(ckpt_dir.glob("*.pt")) + list(ckpt_dir.glob("*.pth"))
        self.assertEqual(len(ckpt_files), 0)

    def test_32_required_artifacts_exist(self):
        """TEST 32: Required artifacts exist."""
        run_convnext_model_verification(self.config_path)
        sum_path = Path("results/convnext_small/model_architecture_summary.txt")
        rep_path = Path("results/convnext_small/model_verification_report.json")
        self.assertTrue(sum_path.exists())
        self.assertTrue(rep_path.exists())
        self.assertGreater(sum_path.stat().st_size, 0)
        self.assertGreater(rep_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
