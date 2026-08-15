"""
ConvNeXt-Small Class Imbalance, Loss Strategies & Balanced Sampling (Module 4).

Provides:
- Class frequency distribution analysis for data/train
- Configurable class weight calculation:
  - Inverse frequency weighting
  - Effective number weighting (Cui et al., CVPR 2019)
- Configurable loss functions:
  - Standard CrossEntropyLoss with Label Smoothing
  - Weighted CrossEntropyLoss
  - Numerically stable Multi-Class Focal Loss (Lin et al.)
- Balanced sampling with torch.utils.data.WeightedRandomSampler
- Zero-support protections
- Artifact generators (JSON report & CSV distribution)
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler


def load_master_class_mapping(mapping_path: Union[str, Path] = "results/convnext_small/class_to_idx.json") -> Dict[str, int]:
    """Load deterministic 38-class master mapping from Module 2."""
    p = Path(mapping_path)
    if not p.exists():
        raise FileNotFoundError(f"Master class mapping not found at {mapping_path}. Complete Module 2 first.")
    with open(p, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    if len(mapping) != 38:
        raise ValueError(f"Expected 38 classes in master mapping, found {len(mapping)}")
    return mapping


def analyze_class_distribution(
    train_dir: Union[str, Path] = "data/train",
    class_to_idx: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    Analyze class-frequency distribution exclusively on data/train.
    Never uses data/val or data/test.
    """
    t_dir = Path(train_dir)
    if not t_dir.exists():
        raise FileNotFoundError(f"Training directory not found at {train_dir}")

    if class_to_idx is None:
        class_to_idx = load_master_class_mapping()

    idx_to_class = {idx: cls_name for cls_name, idx in class_to_idx.items()}
    class_counts = {cls_name: 0 for cls_name in class_to_idx.keys()}

    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".pgm", ".tif", ".tiff", ".webp"}
    for class_folder in t_dir.iterdir():
        if class_folder.is_dir() and class_folder.name in class_counts:
            count = sum(1 for img in class_folder.iterdir() if img.suffix.lower() in valid_extensions and img.is_file())
            class_counts[class_folder.name] = count

    # Zero-support check
    for cls_name, count in class_counts.items():
        if count == 0:
            raise ValueError(f"Zero support detected for class '{cls_name}'. All 38 classes must have samples.")

    counts_list = [class_counts[idx_to_class[i]] for i in range(len(class_to_idx))]
    total_samples = sum(counts_list)
    num_classes = len(class_to_idx)

    min_count = int(np.min(counts_list))
    max_count = int(np.max(counts_list))
    mean_count = float(np.mean(counts_list))
    median_count = float(np.median(counts_list))
    imbalance_ratio = float(max_count / min_count)

    # Class details
    class_details = []
    minority_classes = []
    majority_classes = []

    for i in range(num_classes):
        c_name = idx_to_class[i]
        c_count = counts_list[i]
        c_pct = (c_count / total_samples) * 100.0
        is_minority = c_count < median_count
        is_majority = c_count >= median_count

        if is_minority:
            minority_classes.append(c_name)
        else:
            majority_classes.append(c_name)

        class_details.append({
            "class_index": i,
            "class_name": c_name,
            "sample_count": c_count,
            "percentage": round(c_pct, 4),
            "is_minority": is_minority,
            "is_majority": is_majority,
        })

    # Sort to find lowest 5 and highest 5
    sorted_by_count = sorted(class_details, key=lambda x: x["sample_count"])
    lowest_5 = [item["class_name"] for item in sorted_by_count[:5]]
    highest_5 = [item["class_name"] for item in sorted_by_count[-5:]]

    return {
        "train_dir": str(train_dir),
        "total_train_samples": total_samples,
        "num_classes": num_classes,
        "class_to_idx": class_to_idx,
        "counts_list": counts_list,
        "class_details": class_details,
        "min_class_count": min_count,
        "max_class_count": max_count,
        "mean_class_count": round(mean_count, 2),
        "median_class_count": median_count,
        "imbalance_ratio": round(imbalance_ratio, 4),
        "minority_threshold_rule": "sample_count < median_class_count",
        "minority_classes": minority_classes,
        "majority_classes": majority_classes,
        "lowest_5_classes": lowest_5,
        "highest_5_classes": highest_5,
    }


def compute_class_weights(
    class_counts: Union[List[int], Dict[str, int], np.ndarray],
    method: str = "effective_number",
    beta: float = 0.9999,
    num_classes: int = 38,
) -> torch.FloatTensor:
    """
    Compute normalized class weights for loss weighting or sampling.

    Methods:
    - 'inverse_frequency': weight[c] = total_samples / (num_classes * count[c])
    - 'effective_number': weight[c] = (1 - beta) / (1 - beta^count[c])

    Weights are normalized so that mean(weights) == 1.0.
    """
    if isinstance(class_counts, dict):
        counts = list(class_counts.values())
    else:
        counts = list(class_counts)

    if len(counts) != num_classes:
        raise ValueError(f"Expected {num_classes} class counts, got {len(counts)}")

    counts_arr = np.array(counts, dtype=np.float64)
    if np.any(counts_arr <= 0):
        raise ValueError("All class counts must be strictly positive (> 0) to avoid zero-support division.")

    if method == "inverse_frequency":
        total_samples = np.sum(counts_arr)
        raw_weights = total_samples / (num_classes * counts_arr)
    elif method == "effective_number":
        if not (0.0 < beta < 1.0):
            raise ValueError(f"Beta must be in (0, 1), got {beta}")
        effective_num = 1.0 - np.power(beta, counts_arr)
        raw_weights = (1.0 - beta) / effective_num
    else:
        raise ValueError(f"Unsupported class weight method: '{method}'. Choose 'inverse_frequency' or 'effective_number'.")

    # Normalize weights so that the mean is 1.0
    normalized_weights = raw_weights / np.mean(raw_weights)

    # Check for NaN / Inf
    if np.isnan(normalized_weights).any() or np.isinf(normalized_weights).any():
        raise ValueError("Computed class weights contain NaN or Inf values.")

    return torch.tensor(normalized_weights, dtype=torch.float32)


def build_cross_entropy(label_smoothing: float = 0.0) -> nn.CrossEntropyLoss:
    """Build standard CrossEntropyLoss with optional label smoothing."""
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(f"Label smoothing must be in [0.0, 1.0), got {label_smoothing}")
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def build_weighted_cross_entropy(
    class_weights: torch.Tensor,
    label_smoothing: float = 0.0,
) -> nn.CrossEntropyLoss:
    """Build Weighted CrossEntropyLoss."""
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(f"Label smoothing must be in [0.0, 1.0), got {label_smoothing}")
    if class_weights.ndim != 1 or class_weights.shape[0] != 38:
        raise ValueError(f"Class weights must be a 1D tensor with 38 elements, got shape {class_weights.shape}")
    if torch.isnan(class_weights).any() or torch.isinf(class_weights).any() or (class_weights < 0).any():
        raise ValueError("Class weights must be non-negative, finite numbers without NaN/Inf.")
    return nn.CrossEntropyLoss(weight=class_weights.float(), label_smoothing=label_smoothing)


class FocalLoss(nn.Module):
    """
    Numerically stable Multi-Class Focal Loss.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    When gamma=0 and alpha=None, matches standard CrossEntropyLoss.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        super().__init__()
        if gamma < 0:
            raise ValueError(f"Focal loss gamma must be >= 0, got {gamma}")
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            if alpha.ndim != 1 or alpha.shape[0] != 38:
                raise ValueError(f"Alpha must be a 1D tensor with 38 elements, got shape {alpha.shape}")
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: [B, C]
        targets: [B]
        """
        log_p = F.log_softmax(logits, dim=-1)
        log_pt = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)  # [B]
        pt = log_pt.exp()  # [B]

        if self.gamma == 0.0:
            focal_factor = torch.ones_like(pt)
        else:
            focal_factor = (1.0 - pt).pow(self.gamma)

        loss = -focal_factor * log_pt

        if self.alpha is not None:
            alpha_device = self.alpha.to(logits.device)
            alpha_t = alpha_device.gather(0, targets)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        elif self.reduction == "none":
            return loss
        else:
            raise ValueError(f"Unsupported reduction mode: '{self.reduction}'")


def build_convnext_loss(
    config: Dict[str, Any],
    class_weights: Optional[torch.Tensor] = None,
) -> nn.Module:
    """
    Construct loss function based on YAML configuration strategy:
    - 'cross_entropy'
    - 'weighted_cross_entropy'
    - 'focal'
    """
    loss_cfg = config.get("loss", {})
    strategy = loss_cfg.get("strategy", "cross_entropy")

    label_smoothing = float(loss_cfg.get("label_smoothing", 0.0))

    if strategy == "cross_entropy":
        return build_cross_entropy(label_smoothing=label_smoothing)

    elif strategy == "weighted_cross_entropy":
        if class_weights is None:
            w_cfg = loss_cfg.get("weighted_cross_entropy", {})
            method = w_cfg.get("weight_method", "effective_number")
            beta = float(w_cfg.get("beta", 0.9999))
            analysis = analyze_class_distribution(config.get("data", {}).get("train_dir", "data/train"))
            class_weights = compute_class_weights(analysis["counts_list"], method=method, beta=beta)
        return build_weighted_cross_entropy(class_weights=class_weights, label_smoothing=label_smoothing)

    elif strategy == "focal":
        f_cfg = loss_cfg.get("focal", {})
        gamma = float(f_cfg.get("gamma", 2.0))
        return FocalLoss(gamma=gamma, alpha=class_weights)

    else:
        raise ValueError(
            f"Unsupported loss strategy '{strategy}'. Supported strategies: "
            "['cross_entropy', 'weighted_cross_entropy', 'focal']"
        )


def build_balanced_sampler(
    dataset_or_labels: Any,
    class_weights: Optional[torch.Tensor] = None,
    replacement: bool = True,
    num_samples: Optional[int] = None,
) -> WeightedRandomSampler:
    """
    Construct WeightedRandomSampler for training dataset ONLY.
    """
    if hasattr(dataset_or_labels, "samples"):
        labels = [s[1] for s in dataset_or_labels.samples]
    elif hasattr(dataset_or_labels, "targets"):
        labels = list(dataset_or_labels.targets)
    elif isinstance(dataset_or_labels, (list, tuple, np.ndarray, torch.Tensor)):
        labels = list(dataset_or_labels)
    else:
        # Generic dataset indexing
        labels = [dataset_or_labels[i][1] for i in range(len(dataset_or_labels))]

    labels_arr = np.array(labels, dtype=np.int64)

    if class_weights is None:
        # Calculate inverse frequency per class in this label subset
        unique_classes, counts = np.unique(labels_arr, return_counts=True)
        class_to_weight = {cls: 1.0 / count for cls, count in zip(unique_classes, counts)}
        sample_weights = [class_to_weight[lbl] for lbl in labels_arr]
    else:
        cw = class_weights.cpu().numpy()
        sample_weights = [cw[lbl] for lbl in labels_arr]

    sample_weights_tensor = torch.tensor(sample_weights, dtype=torch.double)
    if num_samples is None:
        num_samples = len(sample_weights)

    return WeightedRandomSampler(weights=sample_weights_tensor, num_samples=num_samples, replacement=replacement)


def build_sampling_strategy(
    config: Dict[str, Any],
    train_dataset: Any,
    class_weights: Optional[torch.Tensor] = None,
) -> Optional[WeightedRandomSampler]:
    """
    Build sampling strategy for training dataset from configuration.
    Returns None for 'standard', WeightedRandomSampler for 'balanced'.
    """
    samp_cfg = config.get("sampling", {})
    strategy = samp_cfg.get("strategy", "standard")

    if strategy == "standard":
        return None
    elif strategy == "balanced":
        b_cfg = samp_cfg.get("balanced", {})
        replacement = bool(b_cfg.get("replacement", True))
        return build_balanced_sampler(
            dataset_or_labels=train_dataset,
            class_weights=class_weights,
            replacement=replacement,
        )
    else:
        raise ValueError(f"Unsupported sampling strategy: '{strategy}'. Supported: ['standard', 'balanced']")


def save_class_imbalance_report(
    analysis: Dict[str, Any],
    inv_weights: torch.Tensor,
    eff_weights: torch.Tensor,
    config: Dict[str, Any],
    output_path: Union[str, Path] = "results/convnext_small/class_imbalance_report.json",
) -> None:
    """Save comprehensive class imbalance report JSON."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    inv_w_list = [round(float(w), 6) for w in inv_weights]
    eff_w_list = [round(float(w), 6) for w in eff_weights]

    report = {
        "total_train_samples": analysis["total_train_samples"],
        "num_classes": analysis["num_classes"],
        "class_counts": {d["class_name"]: d["sample_count"] for d in analysis["class_details"]},
        "class_percentages": {d["class_name"]: d["percentage"] for d in analysis["class_details"]},
        "min_class_count": analysis["min_class_count"],
        "max_class_count": analysis["max_class_count"],
        "mean_class_count": analysis["mean_class_count"],
        "median_class_count": analysis["median_class_count"],
        "imbalance_ratio": analysis["imbalance_ratio"],
        "minority_threshold_rule": analysis["minority_threshold_rule"],
        "minority_classes": analysis["minority_classes"],
        "majority_classes": analysis["majority_classes"],
        "lowest_5_classes": analysis["lowest_5_classes"],
        "highest_5_classes": analysis["highest_5_classes"],
        "class_weights_inverse_frequency": inv_w_list,
        "class_weights_effective_number": eff_w_list,
        "weight_configuration": config.get("loss", {}).get("weighted_cross_entropy", {}),
        "loss_strategy": config.get("loss", {}).get("strategy", "weighted_cross_entropy"),
        "sampling_strategy": config.get("sampling", {}).get("strategy", "balanced"),
        "balanced_sampling_enabled": config.get("sampling", {}).get("strategy") == "balanced",
    }

    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)


def save_class_distribution_csv(
    analysis: Dict[str, Any],
    inv_weights: torch.Tensor,
    eff_weights: torch.Tensor,
    output_path: Union[str, Path] = "results/convnext_small/class_distribution.csv",
) -> None:
    """Save 38-class distribution CSV with both weight schemes."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "class_index",
        "class_name",
        "train_count",
        "train_percentage",
        "inverse_frequency_weight",
        "effective_number_weight",
        "is_minority",
        "is_majority",
    ]

    rows = []
    for detail in analysis["class_details"]:
        idx = detail["class_index"]
        rows.append({
            "class_index": idx,
            "class_name": detail["class_name"],
            "train_count": detail["sample_count"],
            "train_percentage": detail["percentage"],
            "inverse_frequency_weight": round(float(inv_weights[idx]), 6),
            "effective_number_weight": round(float(eff_weights[idx]), 6),
            "is_minority": detail["is_minority"],
            "is_majority": detail["is_majority"],
        })

    with open(out_p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
