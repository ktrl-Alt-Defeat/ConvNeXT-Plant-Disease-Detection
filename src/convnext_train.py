"""
ConvNeXt-Small Production Training & Validation Engine (Module 5).

Provides:
- Reproducibility setup (set_seed)
- Optimizer factory (AdamW on trainable parameters)
- AMP mixed precision with correct scaling/unscaling/clipping ordering
- Robust training loop with NaN/Inf protection
- Validation loop with macro accuracy, precision, recall, and F1
- Early stopping with configurable patience and delta
- Atomic checkpoint saving (best_model.pt & last_model.pt)
- Full checkpoint resumption support
- CSV & structured file logging
- Diagnostic training curve generation
- CLI entrypoint for USER-initiated training execution
"""

import argparse
import csv
import logging
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from src.convnext_checkpoint import load_checkpoint, save_checkpoint
from src.convnext_imbalance import (
    analyze_class_distribution,
    build_convnext_loss,
    build_sampling_strategy,
    compute_class_weights,
    load_master_class_mapping,
)
from src.convnext_metrics import compute_classification_metrics, visualize_training_curves
from src.convnext_model import build_convnext_model
from src.convnext_scheduler import WarmupCosineScheduler, build_convnext_scheduler
from src.convnext_tracking import ExperimentTracker
from src.convnext_utils import load_convnext_config, save_config_snapshot, validate_convnext_config


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Configure comprehensive reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def setup_logger(log_file: Optional[Union[str, Path]] = None) -> logging.Logger:
    """Set up structured Python logger for training engine."""
    logger = logging.getLogger("convnext_train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console Handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File Handler
    if log_file is not None:
        p = Path(log_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(p, mode="a", encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def build_optimizer(model: nn.Module, config: Dict[str, Any]) -> AdamW:
    """Construct AdamW optimizer containing ONLY trainable parameters."""
    opt_cfg = config.get("optimizer", {})
    lr = float(opt_cfg.get("learning_rate", 3e-4))
    weight_decay = float(opt_cfg.get("weight_decay", 1e-4))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if len(trainable_params) == 0:
        raise ValueError("No trainable parameters found in model for optimizer construction.")

    optimizer = AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    return optimizer


class EarlyStopping:
    """
    Early stopping monitor tracking patience and best metric.
    """

    def __init__(
        self,
        patience: int = 10,
        mode: str = "min",
        min_delta: float = 0.0,
        monitor: str = "val_loss",
    ):
        self.patience = int(patience)
        self.mode = mode.lower()
        self.min_delta = float(min_delta)
        self.monitor = monitor
        self.counter = 0
        self.best_score: Optional[float] = None
        self.early_stop = False

    def step(self, current_val: float) -> Tuple[bool, bool]:
        """
        Evaluate new metric value.
        Returns: (should_stop, is_best)
        """
        if self.best_score is None:
            self.best_score = current_val
            self.counter = 0
            return False, True

        is_better = False
        if self.mode == "min":
            if current_val < self.best_score - self.min_delta:
                is_better = True
        elif self.mode == "max":
            if current_val > self.best_score + self.min_delta:
                is_better = True
        else:
            raise ValueError(f"Unsupported EarlyStopping mode: {self.mode}")

        if is_better:
            self.best_score = current_val
            self.counter = 0
            return False, True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True, False
            return False, False

    def state_dict(self) -> Dict[str, Any]:
        return {
            "patience": self.patience,
            "mode": self.mode,
            "min_delta": self.min_delta,
            "monitor": self.monitor,
            "counter": self.counter,
            "best_score": self.best_score,
            "early_stop": self.early_stop,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.patience = state_dict["patience"]
        self.mode = state_dict["mode"]
        self.min_delta = state_dict["min_delta"]
        self.monitor = state_dict["monitor"]
        self.counter = state_dict["counter"]
        self.best_score = state_dict["best_score"]
        self.early_stop = state_dict["early_stop"]


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    max_norm: float = 1.0,
    use_amp: bool = True,
) -> Tuple[float, float, float]:
    """
    Execute one complete training epoch with AMP and gradient clipping.
    Returns: (average_loss, accuracy_percentage, elapsed_time_seconds)
    """
    model.train()
    start_time = time.monotonic()
    total_loss = 0.0
    total_samples = 0
    correct_predictions = 0

    amp_device = "cuda" if device.type == "cuda" else "cpu"
    amp_enabled = use_amp and (device.type == "cuda")

    for step, (images, targets) in enumerate(dataloader):
        # 1. Input Validation
        if images.ndim != 4 or images.shape[1] != 3 or images.shape[2] != 224 or images.shape[3] != 224:
            raise ValueError(f"Invalid batch image shape: {images.shape}. Expected [B, 3, 224, 224].")
        if targets.ndim != 1:
            raise ValueError(f"Invalid batch targets shape: {targets.shape}. Expected [B].")
        if (targets < 0).any() or (targets >= 38).any():
            raise ValueError("Target class indices out of range [0, 37].")

        # 2. Move to device
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if torch.isnan(images).any() or torch.isinf(images).any():
            raise RuntimeError(f"Non-finite values detected in input images at step {step}")

        optimizer.zero_grad(set_to_none=True)

        # 3. AMP Forward & Loss
        with torch.amp.autocast(device_type=amp_device, enabled=amp_enabled):
            logits = model(images)
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                raise RuntimeError(f"Non-finite logits detected during forward pass at step {step}")
            loss = criterion(logits, targets)

        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"Non-finite loss detected at step {step}: {loss.item()}")

        # 4. Scaled Backward, Unscale, Clip, Optimizer Step
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        # 5. Gradient Clipping
        total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)

        # Gradient finite check for standard precision
        if not amp_enabled:
            for p in model.parameters():
                if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
                    raise RuntimeError(f"Non-finite gradients detected after backward pass at step {step}")

        scaler.step(optimizer)
        scaler.update()

        # 6. Accumulate Metrics
        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        preds = torch.argmax(logits.detach(), dim=1)
        correct_predictions += (preds == targets).sum().item()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.monotonic() - start_time

    avg_loss = total_loss / max(1, total_samples)
    accuracy = (correct_predictions / max(1, total_samples)) * 100.0

    return avg_loss, accuracy, elapsed


def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    """
    Execute one complete validation epoch with multi-class macro metrics.
    Returns: (average_val_loss, metrics_dictionary)
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(targets.cpu().numpy().tolist())

    avg_loss = total_loss / max(1, total_samples)
    metrics = compute_classification_metrics(all_preds, all_targets, num_classes=38)

    return avg_loss, metrics


def train(
    config_path: Union[str, Path] = "configs/convnext_small.yaml",
    device_arg: str = "auto",
    resume_path: Optional[Union[str, Path]] = None,
    custom_train_loader: Optional[DataLoader] = None,
    custom_val_loader: Optional[DataLoader] = None,
    max_epochs_override: Optional[int] = None,
    save_dir_override: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Master training routine for ConvNeXt-Small.
    """
    # 1. Load and validate config
    config = load_convnext_config(config_path)
    validate_convnext_config(config)

    # 2. Determine execution device
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda but torch.cuda.is_available() is False")
        device = torch.device("cuda")
    elif device_arg == "cpu":
        device = torch.device("cpu")
    else:
        raise ValueError(f"Invalid device argument: {device_arg}. Choose 'auto', 'cuda', or 'cpu'.")

    # 3. Setup reproducibility
    seed = int(config.get("training", {}).get("seed", config.get("reproducibility", {}).get("seed", 42)))
    set_seed(seed, deterministic=True)

    # 4. Directories & Logging
    log_dir = Path(config.get("outputs", {}).get("log_dir", "logs/convnext_small"))
    ckpt_dir = Path(save_dir_override or config.get("checkpoint", {}).get("directory", "checkpoints/convnext_small"))
    results_dir = Path(config.get("outputs", {}).get("results_dir", config.get("outputs", {}).get("result_dir", "results/convnext_small")))

    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    training_log_path = log_dir / "training.log"
    logger = setup_logger(training_log_path)

    metrics_csv_path = log_dir / "metrics.csv"
    csv_fields = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "val_precision_macro",
        "val_recall_macro",
        "val_f1_macro",
        "learning_rate",
        "epoch_time_seconds",
        "gpu_memory_allocated_mb",
        "gpu_memory_reserved_mb",
        "best_val_loss",
        "is_best",
        "early_stopping_counter",
    ]

    # Save Config Snapshot
    save_config_snapshot(config, "experiments/convnext_small/config_snapshot.yaml")

    total_epochs = max_epochs_override or int(config.get("training", {}).get("epochs", 50))
    batch_size = int(config.get("training", {}).get("batch_size", config.get("data", {}).get("batch_size", 32)))

    # Startup Banner
    logger.info("=" * 50)
    logger.info("CONVNEXT-SMALL TRAINING")
    logger.info("=" * 50)
    logger.info(f"Target Device: {device.type.upper()} | Epochs: {total_epochs} | Batch Size: {batch_size}")

    # Build Model
    model = build_convnext_model(config)
    model.to(device)

    # Class Distribution & Loss Construction
    class_to_idx = load_master_class_mapping()
    train_dir = config.get("data", {}).get("train_dir", "data/train")

    w_method = config.get("loss", {}).get("weighted_cross_entropy", {}).get("weight_method", "effective_number")
    beta = float(config.get("loss", {}).get("weighted_cross_entropy", {}).get("beta", 0.9999))
    try:
        analysis = analyze_class_distribution(train_dir, class_to_idx=class_to_idx)
        class_weights = compute_class_weights(analysis["counts_list"], method=w_method, beta=beta, num_classes=38).to(device)
    except Exception:
        class_weights = None

    criterion = build_convnext_loss(config, class_weights=class_weights)

    # DataLoaders
    if custom_train_loader is not None and custom_val_loader is not None:
        train_loader = custom_train_loader
        val_loader = custom_val_loader
    else:
        from src.convnext_dataset import build_convnext_dataloaders
        train_loader, val_loader, _, _, _ = build_convnext_dataloaders(config)

    # Optimizer, Scheduler, Scaler
    optimizer = build_optimizer(model, config)
    scheduler = build_convnext_scheduler(optimizer, config, total_epochs=total_epochs)

    use_amp = bool(config.get("mixed_precision", {}).get("enabled", True))
    scaler = torch.amp.GradScaler(device=device.type, enabled=(use_amp and device.type == "cuda"))

    # Early Stopping & Tracking
    es_cfg = config.get("early_stopping", {})
    es_patience = int(es_cfg.get("patience", 7))
    es_monitor = str(es_cfg.get("monitor", "val_loss"))
    early_stopping = EarlyStopping(
        patience=es_patience,
        mode=str(es_cfg.get("mode", "min")),
        min_delta=float(es_cfg.get("min_delta", 0.0)),
        monitor=es_monitor,
    )
    tracker = ExperimentTracker(config)

    # Training History & Resume Setup
    start_epoch = 0
    best_val_loss = float("inf")
    best_epoch = 0
    history: Dict[str, List[Any]] = {k: [] for k in csv_fields if k not in ["is_best", "early_stopping_counter"]}
    history["is_best"] = []
    history["early_stopping_counter"] = []

    if resume_path is not None:
        logger.info(f"Resuming training from checkpoint: {resume_path}")
        ckpt_meta = load_checkpoint(
            checkpoint_path=resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
        )
        start_epoch = int(ckpt_meta["epoch"]) + 1
        best_val_loss = float(ckpt_meta["best_val_loss"])
        best_epoch = int(ckpt_meta.get("best_epoch", 0))
        if "early_stopping_counter" in ckpt_meta:
            early_stopping.counter = int(ckpt_meta["early_stopping_counter"])
        if "training_history" in ckpt_meta and isinstance(ckpt_meta["training_history"], dict):
            history = ckpt_meta["training_history"]
        logger.info(f"Resumed successfully at epoch {start_epoch} with best_val_loss: {best_val_loss:.4f}")

    # Prepare CSV file
    if start_epoch == 0 or not metrics_csv_path.exists():
        with open(metrics_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()

    max_norm = float(config.get("gradient", {}).get("max_norm", config.get("gradient", {}).get("clipping", {}).get("max_norm", 1.0)))

    # 11. Main Training Loop
    for epoch in range(start_epoch, total_epochs):
        cur_lr = scheduler.get_last_lr()[0]
        logger.info(f"Epoch [{epoch+1:02d}/{total_epochs:02d}] started...")

        train_loss, train_acc, epoch_time = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            max_norm=max_norm,
            use_amp=use_amp,
        )

        val_loss, val_metrics = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        # Step scheduler (epoch-based)
        scheduler.step()

        # Early stopping step
        should_stop, is_best = early_stopping.step(val_loss)
        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch

        # GPU Memory Logging
        gpu_alloc = round(torch.cuda.memory_allocated(0) / (1024**2), 2) if device.type == "cuda" else 0.0
        gpu_res = round(torch.cuda.memory_reserved(0) / (1024**2), 2) if device.type == "cuda" else 0.0
        gpu_mb_int = int(gpu_alloc)

        # Build Record
        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_acc, 4),
            "val_loss": round(val_loss, 6),
            "val_accuracy": val_metrics["accuracy"],
            "val_precision_macro": val_metrics["precision_macro"],
            "val_recall_macro": val_metrics["recall_macro"],
            "val_f1_macro": val_metrics["f1_macro"],
            "learning_rate": cur_lr,
            "epoch_time_seconds": round(epoch_time, 2),
            "gpu_memory_allocated_mb": gpu_alloc,
            "gpu_memory_reserved_mb": gpu_res,
            "best_val_loss": round(best_val_loss, 6),
            "is_best": is_best,
            "early_stopping_counter": early_stopping.counter,
        }

        # Append to structured history
        for k, v in epoch_record.items():
            if k in history:
                history[k].append(v)

        # Append to CSV
        with open(metrics_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writerow(epoch_record)

        # Log to Tracker (W&B / MLflow)
        tracker.log_metrics(epoch_record, step=epoch)

        # Compute Remaining ETA based on completed epochs
        remaining_epochs = total_epochs - (epoch + 1)
        avg_epoch_time = sum(history["epoch_time_seconds"]) / max(1, len(history["epoch_time_seconds"]))
        eta_seconds = int(remaining_epochs * avg_epoch_time)
        eta_hrs = eta_seconds // 3600
        eta_mins = (eta_seconds % 3600) // 60
        eta_secs = eta_seconds % 60
        eta_str = f"{eta_hrs:02d}:{eta_mins:02d}:{eta_secs:02d}"

        # Checkpoint Saving
        checkpoint_state = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "early_stopping_counter": early_stopping.counter,
            "config": config,
            "seed": seed,
            "class_to_idx": class_to_idx,
            "model_name": "convnext_small",
            "num_classes": 38,
            "loss_strategy": config.get("loss", {}).get("strategy", "weighted_cross_entropy"),
            "sampling_strategy": config.get("sampling", {}).get("strategy", "balanced"),
            "best_epoch": best_epoch,
            "training_history": history,
        }

        # Save last_model.pt and best_model.pt atomically
        last_ckpt_path = ckpt_dir / "last_model.pt"
        best_ckpt_path = ckpt_dir / "best_model.pt"
        save_checkpoint(
            state=checkpoint_state,
            target_path=last_ckpt_path,
            is_best=is_best,
            best_target_path=best_ckpt_path,
        )

        best_str = "YES" if is_best else "NO"
        if is_best:
            logger.info("[Checkpoint] Best model saved.")
        logger.info("[Checkpoint] Last model saved.")

        # ONE PRIMARY SUMMARY TO THE LOG PER EPOCH
        logger.info(
            f"Epoch [{epoch+1:02d}/{total_epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_metrics['accuracy']:.2f}% | "
            f"Macro Precision: {val_metrics['precision_macro']:.4f} | "
            f"Macro Recall: {val_metrics['recall_macro']:.4f} | "
            f"Macro F1: {val_metrics['f1_macro']:.4f} | "
            f"LR: {cur_lr:.6f} | GPU: {gpu_mb_int} MB | "
            f"Time: {epoch_time:.1f}s | Best: {best_str} | ETA: {eta_str}"
        )

        # Update visual training curves
        visualize_training_curves(history, results_dir / "training_curves.png")

        if should_stop:
            logger.info(f"Early stopping triggered at epoch {epoch+1}. Best epoch was {best_epoch+1} with val_loss {best_val_loss:.4f}")
            break

    tracker.finish()
    logger.info("=" * 50)

    return {
        "history": history,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
    }


def main():
    """CLI entry point for USER to manually execute real training."""
    parser = argparse.ArgumentParser(description="ConvNeXt-Small 38-Class Training Engine")
    parser.add_argument("--config", type=str, default="configs/convnext_small.yaml", help="Path to config YAML")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Execution device")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")

    args = parser.parse_args()
    train(config_path=args.config, device_arg=args.device, resume_path=args.resume)


if __name__ == "__main__":
    main()
