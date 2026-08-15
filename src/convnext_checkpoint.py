"""
ConvNeXt-Small Atomic Checkpointing and Integrity Verification (Module 5).

Provides:
- Atomic checkpoint writing via temporary staging (.tmp)
- Checkpoint integrity verification (keys, model name, 38 classes)
- Safe checkpoint loading and state restoration (model, optimizer, scheduler, scaler)
- Zero-corruption protection: existing checkpoints are never overwritten until verification passes
"""

import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn
from torch.optim import Optimizer

REQUIRED_CHECKPOINT_KEYS = {
    "model_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "scaler_state_dict",
    "epoch",
    "best_val_loss",
    "early_stopping_counter",
    "config",
    "seed",
    "class_to_idx",
    "model_name",
    "num_classes",
    "loss_strategy",
    "sampling_strategy",
    "best_epoch",
    "training_history",
}


def verify_checkpoint_dict(ckpt: Dict[str, Any]) -> None:
    """Validate that a loaded checkpoint dictionary adheres to the required schema."""
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid checkpoint type: expected dict, got {type(ckpt)}")

    missing_keys = REQUIRED_CHECKPOINT_KEYS - set(ckpt.keys())
    if missing_keys:
        raise ValueError(f"Checkpoint integrity failure: missing required keys: {sorted(list(missing_keys))}")

    if ckpt.get("model_name") != "convnext_small":
        raise ValueError(f"Model name mismatch: expected 'convnext_small', got '{ckpt.get('model_name')}'")

    if ckpt.get("num_classes") != 38:
        raise ValueError(f"Number of classes mismatch: expected 38, got {ckpt.get('num_classes')}")

    if not isinstance(ckpt.get("model_state_dict"), dict) or len(ckpt["model_state_dict"]) == 0:
        raise ValueError("Checkpoint contains empty or invalid model_state_dict")


def verify_checkpoint_integrity(checkpoint_path: Union[str, Path]) -> bool:
    """Verify integrity of a checkpoint file on disk."""
    p = Path(checkpoint_path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    try:
        ckpt = torch.load(p, map_location="cpu")
        verify_checkpoint_dict(ckpt)
        return True
    except Exception:
        return False


def save_checkpoint(
    state: Dict[str, Any],
    target_path: Union[str, Path],
    is_best: bool = False,
    best_target_path: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Atomically save a checkpoint to target_path and optionally best_target_path.

    Protocol:
    1. Write state dict to target_path.with_suffix('.pt.tmp')
    2. Reload temporary file and verify integrity
    3. Atomically replace target_path with temporary file
    4. If is_best and best_target_path, copy verified target_path to best_target_path atomically
    """
    tgt = Path(target_path)
    tgt.parent.mkdir(parents=True, exist_ok=True)

    # 1. Schema check before writing
    verify_checkpoint_dict(state)

    # 2. Save to temporary file
    tmp_path = tgt.with_name(f"{tgt.stem}_staging.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    try:
        torch.save(state, tmp_path)

        # 3. Verify temporary file integrity
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError("Temporary checkpoint file write failed or produced empty file")

        loaded_tmp = torch.load(tmp_path, map_location="cpu")
        verify_checkpoint_dict(loaded_tmp)

        # 4. Atomic replacement of target
        os.replace(tmp_path, tgt)

        # 5. Handle best model checkpoint
        if is_best and best_target_path is not None:
            best_tgt = Path(best_target_path)
            best_tgt.parent.mkdir(parents=True, exist_ok=True)
            best_tmp = best_tgt.with_name(f"{best_tgt.stem}_staging.tmp")
            if best_tmp.exists():
                best_tmp.unlink()
            shutil.copyfile(tgt, best_tmp)
            os.replace(best_tmp, best_tgt)

    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(f"Atomic checkpoint saving failed: {exc}") from exc

    return tgt


def load_checkpoint(
    checkpoint_path: Union[str, Path],
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """
    Safely load a verified checkpoint and restore states of model, optimizer, scheduler, and scaler.
    """
    p = Path(checkpoint_path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    ckpt = torch.load(p, map_location=device)
    verify_checkpoint_dict(ckpt)

    # Restore Model
    model.load_state_dict(ckpt["model_state_dict"])

    # Restore Optimizer
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    # Restore Scheduler
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    # Restore Scaler
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    return ckpt
