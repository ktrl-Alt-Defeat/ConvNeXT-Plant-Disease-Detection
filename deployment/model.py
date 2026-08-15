"""
ConvNeXt-Small Production Inference Wrapper for FastAPI Deployment.

Responsibilities:
- Reuses exact ConvNeXtSmall architecture from src.convnext_model
- Loads authoritative checkpoint safely and validates 38-class head
- Loads authoritative class mapping (results/convnext_small/class_to_idx.json)
- Runs in model.eval() and torch.inference_mode()
- Parameter immutability check
- Exposes clean predict() interface with Top-1 and Top-5 outputs
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from deployment.config import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_CLASS_MAPPING_PATH,
    EXPECTED_NUM_CLASSES,
    MODEL_NAME,
)
from src.convnext_checkpoint import verify_checkpoint_dict
from src.convnext_model import ConvNeXtSmall


class ConvNeXtInferenceService:
    """
    Singleton-style inference service for ConvNeXt-Small 38-class classification.
    Maintains loaded model, device, and class mappings in memory.
    """

    def __init__(
        self,
        checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_PATH,
        class_mapping_path: Union[str, Path] = DEFAULT_CLASS_MAPPING_PATH,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.class_mapping_path = Path(class_mapping_path)

        # 1. Device Determination
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA was explicitly requested but is not available.")
            self.device = torch.device(device)
        else:
            self.device = device

        self.model: Optional[ConvNeXtSmall] = None
        self.class_to_idx: Dict[str, int] = {}
        self.idx_to_class: Dict[int, str] = {}
        self.initial_params: Dict[str, torch.Tensor] = {}
        self.is_ready: bool = False

        self._initialize()

    def _initialize(self) -> None:
        """Load and validate class mapping, model architecture, and checkpoint weights."""
        # 1. Load and validate class mapping
        if not self.class_mapping_path.is_file():
            raise FileNotFoundError(f"Class mapping file not found at: {self.class_mapping_path}")

        with open(self.class_mapping_path, "r", encoding="utf-8") as f:
            self.class_to_idx = json.load(f)

        if len(self.class_to_idx) != EXPECTED_NUM_CLASSES:
            raise ValueError(
                f"Class mapping mismatch: expected {EXPECTED_NUM_CLASSES} classes, got {len(self.class_to_idx)}"
            )

        indices = set(self.class_to_idx.values())
        expected_indices = set(range(EXPECTED_NUM_CLASSES))
        if indices != expected_indices:
            raise ValueError(f"Class indices must cover 0 through {EXPECTED_NUM_CLASSES - 1}. Found: {indices}")

        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}

        # 2. Checkpoint Existence Check
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found at: {self.checkpoint_path}")

        # 3. Load Checkpoint State
        try:
            ckpt = torch.load(self.checkpoint_path, map_location="cpu")
        except Exception as exc:
            raise RuntimeError(f"Failed to load checkpoint file at {self.checkpoint_path}: {exc}") from exc

        verify_checkpoint_dict(ckpt)

        # 4. Construct ConvNeXt-Small Architecture (Reused from src.convnext_model)
        self.model = ConvNeXtSmall(
            in_chans=3,
            num_classes=EXPECTED_NUM_CLASSES,
            depths=(3, 3, 27, 3),
            dims=(96, 192, 384, 768),
            drop_path_rate=0.0,
            layer_scale_init_value=1e-6,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # 5. Parameter Immutability Clone
        self.initial_params = {name: p.clone().detach() for name, p in self.model.named_parameters()}

        # 6. Verify Model Forward with Dummy Tensor
        dummy = torch.randn(1, 3, 224, 224, device=self.device)
        with torch.inference_mode():
            out = self.model(dummy)
            if out.shape != (1, EXPECTED_NUM_CLASSES):
                raise ValueError(f"Model forward sanity check failed: output shape {out.shape} != (1, {EXPECTED_NUM_CLASSES})")
            if torch.isnan(out).any() or torch.isinf(out).any():
                raise ValueError("Model forward sanity check failed: non-finite logits produced.")

        self.is_ready = True

    def verify_parameter_immutability(self) -> bool:
        """Verify that model parameters have not been modified during inference."""
        if self.model is None:
            return False
        for name, p in self.model.named_parameters():
            if name not in self.initial_params:
                return False
            if not torch.equal(self.initial_params[name], p.data):
                return False
        return True

    def predict(
        self,
        image_tensor: torch.Tensor,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Execute forward inference and return structured prediction response.

        Args:
            image_tensor: Tensor of shape [1, 3, 224, 224] on CPU or target device.
            top_k: Number of highest-probability classes to return (default: 5).

        Returns:
            Dictionary matching PredictionResponse schema.
        """
        if not self.is_ready or self.model is None:
            raise RuntimeError("Inference service is not initialized or model is unavailable.")

        if image_tensor.ndim != 4 or image_tensor.shape[1:] != (3, 224, 224):
            raise ValueError(f"Invalid input tensor shape: {image_tensor.shape}. Expected [1, 3, 224, 224].")

        # Move to active device
        tensor = image_tensor.to(self.device)

        with torch.inference_mode():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1)

        # Verification of probability properties
        probs_np = probs.squeeze(0).cpu().numpy()
        prob_sum = float(np.sum(probs_np))
        if abs(prob_sum - 1.0) > 1e-4:
            raise RuntimeError(f"Probability normalization violation: sum is {prob_sum}")

        # Top-1 Prediction
        top1_idx = int(np.argmax(probs_np))
        top1_class = self.idx_to_class[top1_idx]
        top1_conf = float(probs_np[top1_idx])
        top1_pct = float(round(top1_conf * 100.0, 2))

        # Top-K Predictions
        k = min(top_k, EXPECTED_NUM_CLASSES)
        top_k_indices = np.argsort(-probs_np)[:k]

        top_k_items = []
        for idx in top_k_indices:
            idx_int = int(idx)
            top_k_items.append({
                "class": self.idx_to_class[idx_int],
                "confidence": round(float(probs_np[idx_int]), 4),
            })

        return {
            "predicted_class": top1_class,
            "confidence": round(top1_conf, 4),
            "confidence_percentage": top1_pct,
            "top_5_predictions": top_k_items,
            "model_name": MODEL_NAME,
            "num_classes": EXPECTED_NUM_CLASSES,
        }
