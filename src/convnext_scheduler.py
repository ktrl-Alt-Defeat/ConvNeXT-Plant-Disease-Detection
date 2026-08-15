"""
ConvNeXt-Small Learning Rate Scheduler with Linear Warmup and Cosine Decay (Module 4).

Features:
- Linear Warmup: gradually ramps learning rate from (base_lr * start_factor) to base_lr over warmup_epochs
- Cosine Decay: decays learning rate from base_lr down to min_lr over remaining epochs
- PyTorch Optimizer compatibility:
  - step(epoch=None)
  - get_last_lr()
  - state_dict()
  - load_state_dict()
  - Full resumability
"""

import math
from typing import Any, Dict, List, Optional, Union

import torch
from torch.optim import Optimizer


class WarmupCosineScheduler:
    """
    Linear Warmup followed by Cosine Annealing Learning Rate Scheduler.

    Epoch index is 0-indexed:
    - During warmup (epoch < warmup_epochs):
        lr = base_lr * (start_factor + (1.0 - start_factor) * (epoch / warmup_epochs))
    - After warmup (epoch >= warmup_epochs):
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + cos(pi * progress))
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_epochs: int = 5,
        total_epochs: int = 50,
        warmup_start_factor: float = 0.1,
        min_lr: float = 1e-6,
        last_epoch: int = -1,
    ):
        self.optimizer = optimizer
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.total_epochs = max(1, int(total_epochs))
        self.warmup_start_factor = float(warmup_start_factor)
        self.min_lr = float(min_lr)

        if not (0.0 < self.warmup_start_factor <= 1.0):
            raise ValueError(f"warmup_start_factor must be in (0, 1], got {self.warmup_start_factor}")
        if self.min_lr <= 0:
            raise ValueError(f"min_lr must be > 0, got {self.min_lr}")

        # Store base learning rates per param group
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.last_epoch = last_epoch
        self._last_lr = [lr * self.warmup_start_factor for lr in self.base_lrs]

        self.step()

    def get_lr_for_epoch(self, epoch: int, base_lr: float) -> float:
        """Calculate target learning rate for a specific epoch and base_lr."""
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            # Linear warmup
            alpha = epoch / float(self.warmup_epochs)
            factor = self.warmup_start_factor + (1.0 - self.warmup_start_factor) * alpha
            return base_lr * factor
        else:
            # Cosine decay phase
            if self.total_epochs <= self.warmup_epochs:
                return base_lr
            decay_epochs = self.total_epochs - 1 - self.warmup_epochs
            if decay_epochs <= 0:
                return self.min_lr
            current_decay_epoch = max(0, min(epoch - self.warmup_epochs, decay_epochs))
            progress = current_decay_epoch / float(decay_epochs)
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr + (base_lr - self.min_lr) * cosine_factor

    def get_last_lr(self) -> List[float]:
        """Return the last computed learning rates."""
        return list(self._last_lr)

    def step(self, epoch: Optional[int] = None) -> None:
        """Update learning rates for optimizer param groups."""
        if epoch is None:
            self.last_epoch += 1
            cur_epoch = self.last_epoch
        else:
            self.last_epoch = epoch
            cur_epoch = epoch

        new_lrs = []
        for i, group in enumerate(self.optimizer.param_groups):
            base_lr = self.base_lrs[i]
            lr = self.get_lr_for_epoch(cur_epoch, base_lr)
            group["lr"] = lr
            new_lrs.append(lr)

        self._last_lr = new_lrs

    def state_dict(self) -> Dict[str, Any]:
        """Return the scheduler state dict for checkpointing."""
        return {
            "warmup_epochs": self.warmup_epochs,
            "total_epochs": self.total_epochs,
            "warmup_start_factor": self.warmup_start_factor,
            "min_lr": self.min_lr,
            "base_lrs": self.base_lrs,
            "last_epoch": self.last_epoch,
            "_last_lr": self._last_lr,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Restore scheduler state from state dict."""
        self.warmup_epochs = state_dict["warmup_epochs"]
        self.total_epochs = state_dict["total_epochs"]
        self.warmup_start_factor = state_dict["warmup_start_factor"]
        self.min_lr = state_dict["min_lr"]
        self.base_lrs = state_dict["base_lrs"]
        self.last_epoch = state_dict["last_epoch"]
        self._last_lr = state_dict["_last_lr"]
        for i, group in enumerate(self.optimizer.param_groups):
            group["lr"] = self._last_lr[i]


def build_convnext_scheduler(
    optimizer: Optimizer,
    config: Dict[str, Any],
    total_epochs: Optional[int] = None,
) -> WarmupCosineScheduler:
    """
    Factory function to construct WarmupCosineScheduler from configuration.
    """
    if total_epochs is None:
        total_epochs = int(config.get("training", {}).get("epochs", 50))

    # Read warmup parameters from 'warmup' or 'scheduler.warmup'
    warmup_cfg = config.get("warmup", config.get("scheduler", {}).get("warmup", {}))
    warmup_enabled = warmup_cfg.get("enabled", True)
    warmup_epochs = int(warmup_cfg.get("epochs", 5)) if warmup_enabled else 0
    start_factor = float(warmup_cfg.get("start_factor", 0.1))

    sched_cfg = config.get("scheduler", {})
    min_lr = float(sched_cfg.get("min_lr", 1e-6))

    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        warmup_epochs=warmup_epochs,
        total_epochs=total_epochs,
        warmup_start_factor=start_factor,
        min_lr=min_lr,
    )
    return scheduler
