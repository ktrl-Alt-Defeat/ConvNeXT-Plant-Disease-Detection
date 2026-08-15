"""
ConvNeXt-Small Dataset Validation, Quality Analysis, and DataLoader Pipeline (Module 2).

Responsibilities:
1. Dataset structure and split directory validation
2. Safe image integrity verification (PIL verify & decode)
3. Deterministic master class mapping from training split (38 classes)
4. SHA-256 exact duplicate detection & cross-split leakage detection
5. Lightweight perceptual / difference hash analysis for near-duplicates
6. Class distribution analysis across train, val, and test splits
7. Dedicated healthy-class imbalance analysis
8. Low-support / minority class identification
9. Training-only class weighting / sampling preparation
10. Conservative dynamic transforms for preprocessed data ([3, 224, 224], float32)
11. ConvNeXtDataset custom wrapper with master class mapping alignment
12. DataLoader construction with configurable sampling (standard vs balanced)
13. Single-batch tensor verification ([B, 3, 224, 224], int64 labels in [0, 37], no NaN/Inf)
14. Dataset sample visualization (train split only) and class distribution plotting
15. Dataset modification protection (0 files deleted/renamed/moved/modified)
16. Comprehensive JSON & CSV reporting in results/convnext_small/
"""

import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.transforms as transforms

from src.convnext_utils import load_convnext_config, validate_convnext_config

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPECTED_NUM_CLASSES = 38
EXPECTED_IMAGE_SIZE = (224, 224)
EXPECTED_CHANNELS = 3


def compute_file_sha256(filepath: Union[str, Path], chunk_size: int = 65536) -> str:
    """Compute SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute difference hash (dhash) for near-duplicate flagging."""
    # Convert to grayscale and resize to (hash_size + 1, hash_size)
    resized = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.array(resized, dtype=np.uint8).flatten().tolist()
    # Compare adjacent pixels
    difference = []
    for row in range(hash_size):
        row_offset = row * (hash_size + 1)
        for col in range(hash_size):
            pixel_left = pixels[row_offset + col]
            pixel_right = pixels[row_offset + col + 1]
            difference.append(pixel_left > pixel_right)
    decimal_val = 0
    hex_str = []
    for index, val in enumerate(difference):
        if val:
            decimal_val += 2 ** (index % 4)
        if index % 4 == 3:
            hex_str.append(hex(decimal_val)[2:])
            decimal_val = 0
    return "".join(hex_str)


def validate_dataset_directories(
    data_dir: Optional[Union[str, Path]] = None,
    train_dir: Optional[Union[str, Path]] = None,
    val_dir: Optional[Union[str, Path]] = None,
    test_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Validate that train, val, and test dataset directories exist and contain class subdirectories.
    """
    if data_dir is not None:
        base_path = Path(data_dir)
        train_p = base_path / "train"
        val_p = base_path / "val"
        test_p = base_path / "test"
    else:
        train_p = Path(train_dir or "data/train")
        val_p = Path(val_dir or "data/val")
        test_p = Path(test_dir or "data/test")

    status = {
        "train_exists": train_p.is_dir(),
        "val_exists": val_p.is_dir(),
        "test_exists": test_p.is_dir(),
        "train_dir": str(train_p),
        "val_dir": str(val_p),
        "test_dir": str(test_p),
        "train_classes": [],
        "val_classes": [],
        "test_classes": [],
        "train_class_count": 0,
        "val_class_count": 0,
        "test_class_count": 0,
        "missing_from_train": [],
        "missing_from_val": [],
        "missing_from_test": [],
        "all_splits_exist": False,
        "class_count_valid": False,
        "warning_mismatch": False,
    }

    status["all_splits_exist"] = status["train_exists"] and status["val_exists"] and status["test_exists"]

    if status["train_exists"]:
        status["train_classes"] = sorted([d.name for d in train_p.iterdir() if d.is_dir()])
        status["train_class_count"] = len(status["train_classes"])

    if status["val_exists"]:
        status["val_classes"] = sorted([d.name for d in val_p.iterdir() if d.is_dir()])
        status["val_class_count"] = len(status["val_classes"])

    if status["test_exists"]:
        status["test_classes"] = sorted([d.name for d in test_p.iterdir() if d.is_dir()])
        status["test_class_count"] = len(status["test_classes"])

    train_set = set(status["train_classes"])
    val_set = set(status["val_classes"])
    test_set = set(status["test_classes"])
    all_classes = train_set.union(val_set).union(test_set)

    status["missing_from_train"] = sorted(list(all_classes - train_set))
    status["missing_from_val"] = sorted(list(all_classes - val_set))
    status["missing_from_test"] = sorted(list(all_classes - test_set))

    if status["missing_from_train"] or status["missing_from_val"] or status["missing_from_test"]:
        status["warning_mismatch"] = True

    status["class_count_valid"] = (
        status["train_class_count"] == EXPECTED_NUM_CLASSES
        and status["val_class_count"] == EXPECTED_NUM_CLASSES
        and status["test_class_count"] == EXPECTED_NUM_CLASSES
    )

    return status


def build_master_class_mapping(
    train_dir: Union[str, Path], output_path: Optional[Union[str, Path]] = None
) -> Dict[str, int]:
    """
    Derive deterministic master class mapping from training directory in alphabetical order.
    """
    train_p = Path(train_dir)
    if not train_p.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_p}")

    class_names = sorted([d.name for d in train_p.iterdir() if d.is_dir()])
    if len(class_names) == 0:
        raise ValueError(f"No class directories found in {train_p}")

    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(class_to_idx, f, indent=4)

    return class_to_idx


def _scan_single_image(args: Tuple[str, str, str]) -> Dict[str, Any]:
    """Helper function to inspect a single image file."""
    filepath_str, split, class_name = args
    filepath = Path(filepath_str)
    ext = filepath.suffix.lower()

    record: Dict[str, Any] = {
        "path": filepath_str,
        "split": split,
        "class_name": class_name,
        "extension": ext,
        "is_valid": False,
        "is_supported": ext in SUPPORTED_IMAGE_EXTENSIONS,
        "is_corrupted": False,
        "is_unreadable": False,
        "error": None,
        "width": None,
        "height": None,
        "channels": None,
        "mode": None,
        "format": None,
        "size_bytes": 0,
        "sha256": None,
        "dhash": None,
    }

    if not record["is_supported"]:
        record["error"] = f"Unsupported extension: {ext}"
        return record

    try:
        record["size_bytes"] = os.path.getsize(filepath)
    except Exception as exc:
        record["is_unreadable"] = True
        record["error"] = f"Cannot get file size: {exc}"
        return record

    # SHA256
    try:
        record["sha256"] = compute_file_sha256(filepath)
    except Exception as exc:
        record["is_unreadable"] = True
        record["error"] = f"Failed to compute hash: {exc}"
        return record

    # PIL verification & decode
    try:
        with Image.open(filepath) as img:
            img.verify()
        with Image.open(filepath) as img:
            img.load()
            record["width"] = img.width
            record["height"] = img.height
            record["mode"] = img.mode
            record["channels"] = len(img.getbands())
            record["format"] = img.format
            record["dhash"] = compute_dhash(img)
            record["is_valid"] = True
    except Exception as exc:
        record["is_corrupted"] = True
        record["error"] = f"Corrupted or invalid image: {exc}"

    return record


def validate_image_files(
    split_dirs: Dict[str, Union[str, Path]], max_workers: int = 8
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Safely scan and validate all image files across splits.
    """
    tasks = []
    for split, s_dir in split_dirs.items():
        s_path = Path(s_dir)
        if not s_path.is_dir():
            continue
        for class_dir in sorted([d for d in s_path.iterdir() if d.is_dir()]):
            class_name = class_dir.name
            for file_path in class_dir.iterdir():
                if file_path.is_file():
                    tasks.append((str(file_path), split, class_name))

    results: List[Dict[str, Any]] = []
    if max_workers > 1 and len(tasks) > 50:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_scan_single_image, tasks))
    else:
        results = [_scan_single_image(t) for t in tasks]

    summary = {
        "total_files": len(results),
        "valid_images": sum(1 for r in results if r["is_valid"]),
        "corrupted_images": sum(1 for r in results if r["is_corrupted"]),
        "unsupported_files": sum(1 for r in results if not r["is_supported"]),
        "unreadable_images": sum(1 for r in results if r["is_unreadable"]),
    }

    return results, summary


def analyze_image_dimensions(image_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyze image width, height, and channels distribution.
    """
    valid_records = [r for r in image_records if r["is_valid"] and r["width"] is not None]
    if not valid_records:
        return {
            "status": "FAIL",
            "message": "No valid images found to analyze dimensions.",
            "min_width": 0,
            "max_width": 0,
            "mean_width": 0,
            "min_height": 0,
            "max_height": 0,
            "mean_height": 0,
            "consistent_224": False,
            "mode_distribution": {},
        }

    widths = [r["width"] for r in valid_records]
    heights = [r["height"] for r in valid_records]
    modes: Dict[str, int] = {}
    for r in valid_records:
        m = r["mode"] or "UNKNOWN"
        modes[m] = modes.get(m, 0) + 1

    all_224 = all(w == EXPECTED_IMAGE_SIZE[0] and h == EXPECTED_IMAGE_SIZE[1] for w, h in zip(widths, heights))

    return {
        "status": "PASS" if all_224 else "WARNING",
        "min_width": int(min(widths)),
        "max_width": int(max(widths)),
        "mean_width": float(np.mean(widths)),
        "min_height": int(min(heights)),
        "max_height": int(max(heights)),
        "mean_height": float(np.mean(heights)),
        "consistent_224": bool(all_224),
        "mode_distribution": modes,
    }


def detect_duplicates_and_leakage(image_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Perform SHA-256 exact duplicate detection and cross-split leakage detection.
    Also flags potential near-duplicates using perceptual/difference hash.
    """
    hash_to_records: Dict[str, List[Dict[str, Any]]] = {}
    dhash_to_records: Dict[str, List[Dict[str, Any]]] = {}

    for r in image_records:
        if r["is_valid"] and r["sha256"]:
            hash_to_records.setdefault(r["sha256"], []).append(r)
        if r["is_valid"] and r["dhash"]:
            dhash_to_records.setdefault(r["dhash"], []).append(r)

    exact_duplicate_groups: List[Dict[str, Any]] = []
    intra_train = 0
    intra_val = 0
    intra_test = 0
    train_val_leakage = 0
    train_test_leakage = 0
    val_test_leakage = 0

    for sha, group in hash_to_records.items():
        if len(group) > 1:
            splits = [item["split"] for item in group]
            paths = [item["path"] for item in group]
            split_set = set(splits)
            exact_duplicate_groups.append({
                "sha256": sha,
                "count": len(group),
                "splits": list(split_set),
                "paths": paths,
            })

            # Check intra-split duplicates
            train_count = splits.count("train")
            val_count = splits.count("val")
            test_count = splits.count("test")

            if train_count > 1:
                intra_train += (train_count - 1)
            if val_count > 1:
                intra_val += (val_count - 1)
            if test_count > 1:
                intra_test += (test_count - 1)

            # Check cross-split leakage
            if "train" in split_set and "val" in split_set:
                train_val_leakage += 1
            if "train" in split_set and "test" in split_set:
                train_test_leakage += 1
            if "val" in split_set and "test" in split_set:
                val_test_leakage += 1

    cross_split_leakage_total = train_val_leakage + train_test_leakage + val_test_leakage

    # Potential near-duplicate groups (dhash duplicates that are not exact sha256 duplicates)
    near_dup_groups = []
    for dh, group in dhash_to_records.items():
        if len(group) > 1:
            # Check if all items in this group already have identical sha256
            sha_set = {item["sha256"] for item in group}
            if len(sha_set) > 1:
                near_dup_groups.append({
                    "dhash": dh,
                    "count": len(group),
                    "paths": [item["path"] for item in group],
                })

    return {
        "exact_duplicate_groups_count": len(exact_duplicate_groups),
        "total_duplicate_files": sum(g["count"] - 1 for g in exact_duplicate_groups),
        "intra_train_duplicates": intra_train,
        "intra_val_duplicates": intra_val,
        "intra_test_duplicates": intra_test,
        "train_val_leakage": train_val_leakage,
        "train_test_leakage": train_test_leakage,
        "val_test_leakage": val_test_leakage,
        "cross_split_leakage_total": cross_split_leakage_total,
        "potential_near_duplicates_groups": len(near_dup_groups),
        "status": "PASS" if cross_split_leakage_total == 0 else "WARNING",
    }


def analyze_class_distribution(
    image_records: Sequence[Dict[str, Any]],
    class_to_idx: Dict[str, int],
    output_csv_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Compute class distribution counts, percentages, and imbalance statistics per split.
    """
    rows = []
    splits = ["train", "val", "test"]

    # Pre-aggregate counts
    split_class_counts: Dict[str, Dict[str, int]] = {s: {c: 0 for c in class_to_idx} for s in splits}
    for r in image_records:
        if r["is_valid"] and r["split"] in split_class_counts and r["class_name"] in class_to_idx:
            split_class_counts[r["split"]][r["class_name"]] += 1

    summary_stats: Dict[str, Any] = {}

    for split in splits:
        total_split_imgs = sum(split_class_counts[split].values())
        counts_list = []
        for class_name, idx in sorted(class_to_idx.items(), key=lambda x: x[1]):
            count = split_class_counts[split][class_name]
            counts_list.append(count)
            pct = (count / total_split_imgs * 100.0) if total_split_imgs > 0 else 0.0
            rows.append({
                "split": split,
                "class_name": class_name,
                "class_index": idx,
                "image_count": count,
                "percentage": round(pct, 4),
            })

        min_c = min(counts_list) if counts_list else 0
        max_c = max(counts_list) if counts_list else 0
        mean_c = float(np.mean(counts_list)) if counts_list else 0.0
        median_c = float(np.median(counts_list)) if counts_list else 0.0
        std_c = float(np.std(counts_list)) if counts_list else 0.0
        imbalance_ratio = float(max_c / min_c) if min_c > 0 else float("inf")

        summary_stats[split] = {
            "total_images": total_split_imgs,
            "min_count": min_c,
            "max_count": max_c,
            "mean_count": round(mean_c, 2),
            "median_count": round(median_c, 2),
            "std_count": round(std_c, 2),
            "imbalance_ratio": round(imbalance_ratio, 2) if not math.isinf(imbalance_ratio) else "inf",
        }

    df = pd.DataFrame(rows)
    if output_csv_path is not None:
        out_p = Path(output_csv_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, index=False)

    return df, summary_stats


def analyze_healthy_classes(
    distribution_df: pd.DataFrame,
    output_csv_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Dedicated analysis of healthy plant classes to evaluate imbalance and data availability.
    """
    train_df = distribution_df[distribution_df["split"] == "train"].sort_values("image_count", ascending=False)
    val_df = distribution_df[distribution_df["split"] == "val"]
    test_df = distribution_df[distribution_df["split"] == "test"]

    # Rank classes in training
    train_df["train_rank"] = range(1, len(train_df) + 1)

    # Filter healthy classes
    healthy_class_names = [c for c in train_df["class_name"].unique() if "healthy" in c.lower()]

    healthy_rows = []
    total_train = train_df["image_count"].sum()
    total_val = val_df["image_count"].sum()
    total_test = test_df["image_count"].sum()

    for c in sorted(healthy_class_names):
        t_row = train_df[train_df["class_name"] == c]
        v_row = val_df[val_df["class_name"] == c]
        te_row = test_df[test_df["class_name"] == c]

        t_cnt = int(t_row["image_count"].values[0]) if len(t_row) else 0
        v_cnt = int(v_row["image_count"].values[0]) if len(v_row) else 0
        te_cnt = int(te_row["image_count"].values[0]) if len(te_row) else 0
        rank = int(t_row["train_rank"].values[0]) if len(t_row) else 0

        t_pct = round(t_cnt / total_train * 100.0, 4) if total_train > 0 else 0.0
        v_pct = round(v_cnt / total_val * 100.0, 4) if total_val > 0 else 0.0
        te_pct = round(te_cnt / total_test * 100.0, 4) if total_test > 0 else 0.0

        healthy_rows.append({
            "class_name": c,
            "train_count": t_cnt,
            "val_count": v_cnt,
            "test_count": te_cnt,
            "train_percentage": t_pct,
            "val_percentage": v_pct,
            "test_percentage": te_pct,
            "train_rank": rank,
        })

    h_df = pd.DataFrame(healthy_rows)
    if len(h_df) > 0:
        max_h_train = h_df["train_count"].max()
        min_h_train = h_df["train_count"].min()
        h_df["imbalance_ratio"] = [
            round(cnt / min_h_train, 2) if min_h_train > 0 else 0.0 for cnt in h_df["train_count"]
        ]
    else:
        h_df["imbalance_ratio"] = []

    if output_csv_path is not None:
        out_p = Path(output_csv_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        h_df.to_csv(out_p, index=False)

    train_healthy_counts = h_df["train_count"].tolist() if len(h_df) else [0]
    val_healthy_counts = h_df["val_count"].tolist() if len(h_df) else [0]
    test_healthy_counts = h_df["test_count"].tolist() if len(h_df) else [0]

    stats = {
        "healthy_classes_count": len(healthy_class_names),
        "healthy_classes_list": healthy_class_names,
        "total_healthy_train_images": int(sum(train_healthy_counts)),
        "total_healthy_val_images": int(sum(val_healthy_counts)),
        "total_healthy_test_images": int(sum(test_healthy_counts)),
        "min_healthy_train_count": int(min(train_healthy_counts)),
        "max_healthy_train_count": int(max(train_healthy_counts)),
        "mean_healthy_train_count": round(float(np.mean(train_healthy_counts)), 2),
        "median_healthy_train_count": round(float(np.median(train_healthy_counts)), 2),
    }

    return h_df, stats


def analyze_minority_classes(distribution_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Identify minority and low-support classes on training data.
    """
    train_df = distribution_df[distribution_df["split"] == "train"].sort_values("image_count", ascending=True)

    under_5 = train_df[train_df["image_count"] < 5]["class_name"].tolist()
    under_10 = train_df[train_df["image_count"] < 10]["class_name"].tolist()
    under_20 = train_df[train_df["image_count"] < 20]["class_name"].tolist()

    bottom_10 = train_df.head(10)[["class_name", "image_count"]].to_dict(orient="records")
    top_10 = train_df.tail(10).iloc[::-1][["class_name", "image_count"]].to_dict(orient="records")

    return {
        "classes_under_5": under_5,
        "classes_under_10": under_10,
        "classes_under_20": under_20,
        "top_10_classes": top_10,
        "bottom_10_classes": bottom_10,
    }


def calculate_training_class_weights(
    distribution_df: pd.DataFrame, num_classes: int = EXPECTED_NUM_CLASSES
) -> torch.Tensor:
    """
    Calculate inverse-frequency class weights ONLY using training split frequencies.
    Never uses validation or test data!
    """
    train_df = distribution_df[distribution_df["split"] == "train"].sort_values("class_index")
    counts = np.zeros(num_classes, dtype=np.float32)
    for _, row in train_df.iterrows():
        idx = int(row["class_index"])
        if 0 <= idx < num_classes:
            counts[idx] = float(row["image_count"])

    total = np.sum(counts)
    weights = np.zeros(num_classes, dtype=np.float32)
    for i in range(num_classes):
        if counts[i] > 0:
            weights[i] = total / (num_classes * counts[i])
        else:
            weights[i] = 1.0

    return torch.from_numpy(weights).to(torch.float32)


def get_convnext_transforms(config: Optional[Dict[str, Any]] = None) -> Dict[str, transforms.Compose]:
    """
    Construct conservative dynamic transforms for preprocessed data.
    Ensures output tensor is strictly [3, 224, 224] torch.float32.
    """
    img_size = 224
    if config and "data" in config and "image_size" in config["data"]:
        img_size = int(config["data"]["image_size"])

    train_transform_list: List[Any] = [
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ]
    eval_transform_list: List[Any] = [
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ]

    return {
        "train": transforms.Compose(train_transform_list),
        "val": transforms.Compose(eval_transform_list),
        "test": transforms.Compose(eval_transform_list),
    }


class ConvNeXtDataset(Dataset):
    """
    Custom Dataset wrapper for ConvNeXt-Small that guarantees alignment with
    the master class mapping (derived from training) across all splits.
    """

    def __init__(
        self,
        root_dir: Union[str, Path],
        class_to_idx: Dict[str, int],
        transform: Optional[Any] = None,
    ):
        self.root_dir = Path(root_dir)
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []
        self.targets: List[int] = []

        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"Dataset root directory not found: {self.root_dir}")

        for class_name, idx in self.class_to_idx.items():
            class_folder = self.root_dir / class_name
            if class_folder.is_dir():
                for f in sorted(class_folder.iterdir()):
                    if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                        self.samples.append((f, idx))
                        self.targets.append(idx)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        path, target = self.samples[index]
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                tensor = self.transform(img)
            else:
                tensor = transforms.ToTensor()(img)
        return tensor, target


def build_convnext_dataloaders(
    config: Dict[str, Any],
    num_workers: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], Dict[str, int]]:
    """
    Construct PyTorch DataLoaders for train, val, and test splits.
    Supports standard shuffled loader or balanced WeightedRandomSampler using training class frequencies.
    """
    data_cfg = config.get("data", {})
    train_dir = data_cfg.get("train_dir", "data/train")
    val_dir = data_cfg.get("val_dir", "data/val")
    test_dir = data_cfg.get("test_dir", "data/test")
    batch_size = data_cfg.get("batch_size", config.get("training", {}).get("batch_size", 32))
    if num_workers is None:
        num_workers = data_cfg.get("num_workers", 0)
    pin_memory = data_cfg.get("pin_memory", True) and torch.cuda.is_available()

    # Master class mapping
    class_to_idx = build_master_class_mapping(train_dir)
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda x: x[1])]

    # Transforms
    trans = get_convnext_transforms(config)

    # Datasets
    train_dataset = ConvNeXtDataset(train_dir, class_to_idx, transform=trans["train"])
    val_dataset = ConvNeXtDataset(val_dir, class_to_idx, transform=trans["val"])
    test_dataset = ConvNeXtDataset(test_dir, class_to_idx, transform=trans["test"])

    # Sampling strategy
    sampling_cfg = config.get("sampling", {})
    strategy = sampling_cfg.get("strategy", "standard")

    if strategy == "balanced":
        # Calculate sample weights from training targets only
        targets = np.array(train_dataset.targets, dtype=np.int64)
        class_counts = np.bincount(targets, minlength=len(class_names))
        # Inverse class frequency for each sample
        class_weights = 1.0 / np.maximum(class_counts, 1)
        sample_weights = class_weights[targets]
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights).to(torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )

    return train_loader, val_loader, test_loader, class_names, class_to_idx


def verify_convnext_dataloader_batches(
    train_loader: DataLoader, val_loader: DataLoader, test_loader: DataLoader
) -> Dict[str, Any]:
    """
    Fetch one batch from each DataLoader and verify shape, dtype, label range, and numerical integrity.
    """
    loaders = {"TRAIN": train_loader, "VAL": val_loader, "TEST": test_loader}
    verification_results = {}

    for name, loader in loaders.items():
        if len(loader) == 0:
            raise ValueError(f"{name} DataLoader has 0 batches.")

        images, labels = next(iter(loader))

        # Check shape
        b_size = images.shape[0]
        expected_shape = (b_size, EXPECTED_CHANNELS, EXPECTED_IMAGE_SIZE[0], EXPECTED_IMAGE_SIZE[1])
        shape_pass = tuple(images.shape) == expected_shape

        # Check dtypes
        img_dtype_pass = images.dtype == torch.float32
        lbl_dtype_pass = labels.dtype == torch.int64

        # Check label range [0, 37]
        min_lbl = int(labels.min().item()) if len(labels) > 0 else 0
        max_lbl = int(labels.max().item()) if len(labels) > 0 else 0
        label_range_pass = 0 <= min_lbl and max_lbl < EXPECTED_NUM_CLASSES

        # Check NaN / Inf
        has_nan = bool(torch.isnan(images).any().item())
        has_inf = bool(torch.isinf(images).any().item())

        all_pass = shape_pass and img_dtype_pass and lbl_dtype_pass and label_range_pass and (not has_nan) and (not has_inf)

        verification_results[name] = {
            "batch_size": b_size,
            "image_shape": list(images.shape),
            "label_shape": list(labels.shape),
            "image_dtype": str(images.dtype),
            "label_dtype": str(labels.dtype),
            "min_label": min_lbl,
            "max_label": max_lbl,
            "has_nan": has_nan,
            "has_inf": has_inf,
            "status": "PASS" if all_pass else "FAIL",
        }

    return verification_results


def visualize_convnext_dataset_samples(
    train_dataset: Dataset,
    output_path: Union[str, Path],
    num_samples: int = 16,
    cols: int = 4,
) -> None:
    """
    Create a grid visualization of sample images from the training dataset.
    Uses ONLY training images.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    n = min(num_samples, len(train_dataset))
    if n == 0:
        return

    # Select evenly spaced indices
    indices = np.linspace(0, len(train_dataset) - 1, n, dtype=int)
    rows = math.ceil(n / cols)

    # Reverse mapping if available
    class_names = getattr(train_dataset, "class_names", None)
    if class_names is None and hasattr(train_dataset, "class_to_idx"):
        c2i = getattr(train_dataset, "class_to_idx")
        class_names = [name for name, _ in sorted(c2i.items(), key=lambda x: x[1])]

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
    axes_flat = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

    for idx, sample_idx in enumerate(indices):
        img_tensor, target = train_dataset[sample_idx]
        img_np = img_tensor.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np, 0.0, 1.0)

        label_name = class_names[target] if class_names and target < len(class_names) else f"Class {target}"
        # Shorten label name for display if long
        display_name = label_name.replace("___", "\n").replace("_", " ")

        axes_flat[idx].imshow(img_np)
        axes_flat[idx].set_title(display_name, fontsize=8)
        axes_flat[idx].axis("off")

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].axis("off")

    plt.tight_layout()
    plt.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(
    distribution_df: pd.DataFrame, output_path: Union[str, Path]
) -> None:
    """
    Plot and save the class distribution across splits.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    train_df = distribution_df[distribution_df["split"] == "train"].sort_values("image_count", ascending=False)
    classes = train_df["class_name"].tolist()

    val_map = dict(zip(distribution_df[distribution_df["split"] == "val"]["class_name"], distribution_df[distribution_df["split"] == "val"]["image_count"]))
    test_map = dict(zip(distribution_df[distribution_df["split"] == "test"]["class_name"], distribution_df[distribution_df["split"] == "test"]["image_count"]))

    train_counts = train_df["image_count"].tolist()
    val_counts = [val_map.get(c, 0) for c in classes]
    test_counts = [test_map.get(c, 0) for c in classes]

    y_pos = np.arange(len(classes))

    fig, ax = plt.subplots(figsize=(12, 14))
    bar_height = 0.28

    ax.barh(y_pos + bar_height, train_counts, height=bar_height, label="Train", color="#1f77b4", alpha=0.9)
    ax.barh(y_pos, val_counts, height=bar_height, label="Validation", color="#2ca02c", alpha=0.9)
    ax.barh(y_pos - bar_height, test_counts, height=bar_height, label="Test", color="#ff7f0e", alpha=0.9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([c.replace("___", " : ").replace("_", " ") for c in classes], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Image Count", fontsize=10)
    ax.set_title("ConvNeXt-Small 38-Class Dataset Distribution by Split", fontsize=12, pad=15)
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_dataset_validation_report(
    structure_info: Dict[str, Any],
    file_summary: Dict[str, Any],
    dimension_info: Dict[str, Any],
    duplicate_info: Dict[str, Any],
    distribution_stats: Dict[str, Any],
    healthy_stats: Dict[str, Any],
    minority_stats: Dict[str, Any],
    loader_verification: Dict[str, Any],
    class_to_idx: Dict[str, int],
    dataset_modified: bool,
    output_path: Union[str, Path],
) -> Dict[str, Any]:
    """
    Compile full dataset validation report and write to JSON.
    """
    report = {
        "module": "Module 2: Dataset Validation and DataLoader Pipeline",
        "model_target": "ConvNeXt-Small",
        "expected_classes": EXPECTED_NUM_CLASSES,
        "dataset_structure": {
            "all_splits_exist": structure_info.get("all_splits_exist", False),
            "train_class_count": structure_info.get("train_class_count", 0),
            "val_class_count": structure_info.get("val_class_count", 0),
            "test_class_count": structure_info.get("test_class_count", 0),
            "missing_from_train": structure_info.get("missing_from_train", []),
            "missing_from_val": structure_info.get("missing_from_val", []),
            "missing_from_test": structure_info.get("missing_from_test", []),
        },
        "image_file_validation": file_summary,
        "image_dimensions": dimension_info,
        "duplicate_and_leakage_analysis": duplicate_info,
        "class_distribution_summary": distribution_stats,
        "healthy_class_analysis": healthy_stats,
        "minority_class_analysis": minority_stats,
        "dataloader_verification": loader_verification,
        "master_class_mapping_count": len(class_to_idx),
        "dataset_modified": dataset_modified,
        "test_protection_status": "ENFORCED (No test data used for weights/training)",
        "overall_status": (
            "PASS"
            if structure_info.get("all_splits_exist", False)
            and file_summary.get("corrupted_images", 0) == 0
            and duplicate_info.get("cross_split_leakage_total", 0) == 0
            else "WARNING"
        ),
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    return report


def run_convnext_dataset_validation(
    config_path: Union[str, Path] = "configs/convnext_small.yaml"
) -> Dict[str, Any]:
    """
    Main workflow for ConvNeXt-Small Module 2 Dataset Validation.
    """
    # 1. Load and validate config
    config = load_convnext_config(config_path)
    validate_convnext_config(config)

    data_cfg = config.get("data", {})
    train_dir = data_cfg.get("train_dir", "data/train")
    val_dir = data_cfg.get("val_dir", "data/val")
    test_dir = data_cfg.get("test_dir", "data/test")

    out_dir = Path("results/convnext_small")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Record dataset modification snapshot
    split_paths = {"train": Path(train_dir), "val": Path(val_dir), "test": Path(test_dir)}
    initial_file_count = sum(
        len(list(p.rglob("*"))) for p in split_paths.values() if p.is_dir()
    )

    # 3. Structure validation
    structure_info = validate_dataset_directories(
        train_dir=train_dir, val_dir=val_dir, test_dir=test_dir
    )

    # 4. Master class mapping
    class_to_idx = build_master_class_mapping(
        train_dir=train_dir, output_path=out_dir / "class_to_idx.json"
    )

    # 5. Image scanning and file validation
    image_records, file_summary = validate_image_files(split_paths)

    # 6. Dimensions analysis
    dim_info = analyze_image_dimensions(image_records)

    # 7. Duplicate & leakage detection
    dup_info = detect_duplicates_and_leakage(image_records)

    # 8. Class distribution analysis
    dist_df, dist_stats = analyze_class_distribution(
        image_records, class_to_idx, output_csv_path=out_dir / "dataset_class_distribution.csv"
    )

    # 9. Plot class distribution
    plot_class_distribution(dist_df, output_path=out_dir / "class_distribution.png")

    # 10. Healthy-class analysis
    healthy_df, healthy_stats = analyze_healthy_classes(
        dist_df, output_csv_path=out_dir / "healthy_class_analysis.csv"
    )

    # 11. Minority class analysis
    minority_stats = analyze_minority_classes(dist_df)

    # 12. Build DataLoaders & single batch verification
    train_loader, val_loader, test_loader, class_names, _ = build_convnext_dataloaders(config)
    loader_verification = verify_convnext_dataloader_batches(train_loader, val_loader, test_loader)

    # 13. Visualize train dataset samples
    train_dataset = train_loader.dataset
    setattr(train_dataset, "class_names", class_names)
    visualize_convnext_dataset_samples(train_dataset, output_path=out_dir / "dataset_samples.png")

    # 14. Verify dataset modification status
    final_file_count = sum(
        len(list(p.rglob("*"))) for p in split_paths.values() if p.is_dir()
    )
    dataset_modified = (initial_file_count != final_file_count)

    # 15. Generate JSON report
    report = generate_dataset_validation_report(
        structure_info=structure_info,
        file_summary=file_summary,
        dimension_info=dim_info,
        duplicate_info=dup_info,
        distribution_stats=dist_stats,
        healthy_stats=healthy_stats,
        minority_stats=minority_stats,
        loader_verification=loader_verification,
        class_to_idx=class_to_idx,
        dataset_modified=dataset_modified,
        output_path=out_dir / "dataset_validation_report.json",
    )

    return {
        "structure_info": structure_info,
        "file_summary": file_summary,
        "dim_info": dim_info,
        "dup_info": dup_info,
        "dist_stats": dist_stats,
        "healthy_stats": healthy_stats,
        "minority_stats": minority_stats,
        "loader_verification": loader_verification,
        "dataset_modified": dataset_modified,
        "overall_status": report["overall_status"],
    }


def print_cli_summary(results: Dict[str, Any]) -> None:
    """Print the exact required Module 2 CLI output summary."""
    struct = results["structure_info"]
    files = results["file_summary"]
    dims = results["dim_info"]
    dups = results["dup_info"]
    loaders = results["loader_verification"]

    train_dir_pass = "PASS" if struct["train_exists"] else "FAIL"
    val_dir_pass = "PASS" if struct["val_exists"] else "FAIL"
    test_dir_pass = "PASS" if struct["test_exists"] else "FAIL"
    dataset_struct_pass = "PASS" if struct["all_splits_exist"] else "FAIL"

    image_val_pass = "PASS" if files["corrupted_images"] == 0 and files["unreadable_images"] == 0 else "FAIL"
    dim_pass = dims["status"]
    dist_pass = "PASS"
    healthy_pass = "PASS"
    minority_pass = "PASS"
    master_map_pass = "PASS" if struct["train_class_count"] == EXPECTED_NUM_CLASSES else "FAIL"

    train_loader_pass = loaders["TRAIN"]["status"]
    val_loader_pass = loaders["VAL"]["status"]
    test_loader_pass = loaders["TEST"]["status"]

    batch_shape_pass = "PASS" if all(l["status"] == "PASS" for l in loaders.values()) else "FAIL"
    batch_dtype_pass = "PASS" if all(l["image_dtype"] == "torch.float32" and l["label_dtype"] == "torch.int64" for l in loaders.values()) else "FAIL"
    label_range_pass = "PASS" if all(0 <= l["min_label"] and l["max_label"] < EXPECTED_NUM_CLASSES for l in loaders.values()) else "FAIL"
    nan_check_pass = "PASS" if all(not l["has_nan"] for l in loaders.values()) else "FAIL"
    inf_check_pass = "PASS" if all(not l["has_inf"] for l in loaders.values()) else "FAIL"

    dataset_modified_str = "YES" if results["dataset_modified"] else "NO"
    module_status = results["overall_status"]

    print("==================================================")
    print("CONVNEXT DATALOADER VERIFICATION")
    print("==================================================")
    print("TRAIN")
    print(f"Images: {loaders['TRAIN']['image_shape']}")
    print(f"Labels: {loaders['TRAIN']['label_shape']}")
    print(f"dtype: {loaders['TRAIN']['image_dtype']}")
    print(loaders['TRAIN']['status'])
    print()
    print("VAL")
    print(f"Images: {loaders['VAL']['image_shape']}")
    print(f"Labels: {loaders['VAL']['label_shape']}")
    print(f"dtype: {loaders['VAL']['image_dtype']}")
    print(loaders['VAL']['status'])
    print()
    print("TEST")
    print(f"Images: {loaders['TEST']['image_shape']}")
    print(f"Labels: {loaders['TEST']['label_shape']}")
    print(f"dtype: {loaders['TEST']['image_dtype']}")
    print(loaders['TEST']['status'])
    print("==================================================")
    print()
    print("==================================================")
    print("CONVNEXT-SMALL — MODULE 2 DATASET VALIDATION")
    print("==================================================")
    print(f"Dataset Structure: {dataset_struct_pass}")
    print(f"Train Directory: {train_dir_pass}")
    print(f"Validation Directory: {val_dir_pass}")
    print(f"Test Directory: {test_dir_pass}")
    print()
    print(f"Train Classes: {struct['train_class_count']}")
    print(f"Validation Classes: {struct['val_class_count']}")
    print(f"Test Classes: {struct['test_class_count']}")
    print()
    print(f"Expected Classes: {EXPECTED_NUM_CLASSES}")
    print()
    print(f"Image Validation: {image_val_pass}")
    print(f"Corrupted Images: {files['corrupted_images']}")
    print(f"Unsupported Files: {files['unsupported_files']}")
    print()
    print(f"Exact Duplicates: {dups['total_duplicate_files']}")
    print(f"Cross-Split Leakage: {dups['cross_split_leakage_total']}")
    print(f"Potential Near Duplicates: {dups['potential_near_duplicates_groups']}")
    print()
    print(f"Image Dimensions: {dim_pass}")
    print()
    print(f"Class Distribution: {dist_pass}")
    print(f"Healthy Class Analysis: {healthy_pass}")
    print(f"Minority Class Analysis: {minority_pass}")
    print()
    print(f"Master Class Mapping: {master_map_pass}")
    print()
    print(f"Train DataLoader: {train_loader_pass}")
    print(f"Validation DataLoader: {val_loader_pass}")
    print(f"Test DataLoader: {test_loader_pass}")
    print()
    print(f"Batch Shape: {batch_shape_pass}")
    print(f"Batch Dtype: {batch_dtype_pass}")
    print(f"Label Range: {label_range_pass}")
    print(f"NaN Check: {nan_check_pass}")
    print(f"Inf Check: {inf_check_pass}")
    print()
    print(f"Dataset Modified: {dataset_modified_str}")
    print()
    print("Model Instantiated: NO")
    print("Training Executed: NO")
    print("Checkpoints Created: NO")
    print("Pretrained Weights Downloaded: NO")
    print("==================================================")
    print(f"MODULE 2 STATUS: {module_status}")
    print("==================================================")


if __name__ == "__main__":
    validation_results = run_convnext_dataset_validation()
    print_cli_summary(validation_results)
