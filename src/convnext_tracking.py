"""
ConvNeXt-Small Experiment Tracking Wrapper (W&B and MLflow) (Module 5).

Provides:
- Safe optional W&B logging
- Safe optional MLflow logging
- Zero-crash fallback when tracking is disabled or libraries are not installed
- Local verification safety (no forced network connections)
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union


class ExperimentTracker:
    """
    Unified experiment tracking manager supporting optional W&B and MLflow.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # Determine W&B state
        wandb_cfg = config.get("tracking", {}).get("wandb", config.get("experiment_tracking", {}).get("wandb", {}))
        self.wandb_enabled = bool(wandb_cfg.get("enabled", False))

        # Determine MLflow state
        mlflow_cfg = config.get("tracking", {}).get("mlflow", config.get("experiment_tracking", {}).get("mlflow", {}))
        self.mlflow_enabled = bool(mlflow_cfg.get("enabled", False))

        self.wandb_run = None
        self.mlflow_active = False

        if self.wandb_enabled:
            self._init_wandb()

        if self.mlflow_enabled:
            self._init_mlflow()

    def _init_wandb(self) -> None:
        try:
            import wandb
            self.wandb_run = wandb.init(
                project=self.config.get("experiment", {}).get("name", "convnext_small_38class"),
                config=self.config,
                reinit=True,
            )
        except Exception as exc:
            print(f"Warning: W&B initialization failed ({exc}). Continuing without W&B.")
            self.wandb_enabled = False

    def _init_mlflow(self) -> None:
        try:
            import mlflow
            mlflow.set_experiment(self.config.get("experiment", {}).get("name", "convnext_small_38class"))
            self.mlflow_active = True
        except Exception as exc:
            print(f"Warning: MLflow initialization failed ({exc}). Continuing without MLflow.")
            self.mlflow_enabled = False

    def log_metrics(self, metrics: Dict[str, Any], step: int) -> None:
        """Log key-value metrics at a specific epoch/step."""
        if self.wandb_enabled and self.wandb_run is not None:
            try:
                import wandb
                wandb.log(metrics, step=step)
            except Exception:
                pass

        if self.mlflow_enabled and self.mlflow_active:
            try:
                import mlflow
                for k, v in metrics.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(k, float(v), step=step)
            except Exception:
                pass

    def log_artifact(self, file_path: Union[str, Path]) -> None:
        """Log an artifact file (e.g. training curves, reports)."""
        p = Path(file_path)
        if not p.exists():
            return

        if self.wandb_enabled and self.wandb_run is not None:
            try:
                import wandb
                artifact = wandb.Artifact(p.stem, type="output")
                artifact.add_file(str(p))
                self.wandb_run.log_artifact(artifact)
            except Exception:
                pass

        if self.mlflow_enabled and self.mlflow_active:
            try:
                import mlflow
                mlflow.log_artifact(str(p))
            except Exception:
                pass

    def finish(self) -> None:
        """Cleanly finish active experiment tracking runs."""
        if self.wandb_enabled and self.wandb_run is not None:
            try:
                import wandb
                wandb.finish()
            except Exception:
                pass
            self.wandb_run = None

        if self.mlflow_enabled and self.mlflow_active:
            try:
                import mlflow
                mlflow.end_run()
            except Exception:
                pass
            self.mlflow_active = False
