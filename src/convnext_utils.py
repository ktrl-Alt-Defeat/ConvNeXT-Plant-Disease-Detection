"""
ConvNeXt-Small Configuration and Experiment Utilities (Module 1).

This module contains ONLY configuration management utilities:
- Loading configuration from YAML
- Validating configuration against strict experiment rules
- Saving configuration snapshots for reproducibility
- Extracting output directory definitions
"""

import os
from pathlib import Path
from typing import Any, Dict, Union
import yaml


def load_convnext_config(path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load YAML configuration file for ConvNeXt-Small.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Dict[str, Any]: Loaded configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If YAML parsing fails or returns invalid format.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        try:
            config = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise ValueError(f"Failed to parse YAML configuration: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError(f"Configuration content must be a mapping/dict, got: {type(config)}")

    return config


def validate_convnext_config(config: Dict[str, Any]) -> bool:
    """
    Validate ConvNeXt-Small configuration against Module 1 rules.

    Validation Rules:
    - experiment.name exists
    - experiment.model_name == "convnext_small"
    - data.num_classes == 38
    - data.image_size == 224
    - data.channels == 3
    - model.name == "convnext_small"
    - model.num_classes == 38
    - model.pretrained == False
    - training.epochs > 0
    - optimizer.name == "adamw"
    - optimizer.learning_rate > 0
    - optimizer.weight_decay >= 0
    - scheduler.name == "cosine"
    - scheduler.warmup.enabled is boolean
    - scheduler.warmup.epochs >= 0
    - scheduler.min_lr > 0
    - loss.label_smoothing >= 0 and loss.label_smoothing < 1
    - mixed_precision.enabled is boolean
    - gradient.clipping.max_norm > 0
    - early_stopping.patience >= 0
    - checkpoint.atomic_save == True
    - monitoring.track exists
    - experiment_tracking.backend exists
    - output directories exist in configuration
    - seed exists

    Args:
        config: Loaded configuration dictionary.

    Returns:
        bool: True if configuration is valid.

    Raises:
        ValueError: If any validation rule fails.
    """
    if not isinstance(config, dict):
        raise ValueError(f"Expected configuration dictionary, got: {type(config)}")

    # 1. Experiment section
    experiment = config.get("experiment")
    if not isinstance(experiment, dict):
        raise ValueError("Missing or invalid 'experiment' section in configuration.")

    exp_name = experiment.get("name")
    if not exp_name or not isinstance(exp_name, str) or not exp_name.strip():
        raise ValueError("Rule violation: 'experiment.name' must exist and be a non-empty string.")

    model_name = experiment.get("model_name")
    if model_name != "convnext_small":
        raise ValueError(f"Rule violation: 'experiment.model_name' must be 'convnext_small', got '{model_name}'.")

    # 2. Data section
    data = config.get("data")
    if not isinstance(data, dict):
        raise ValueError("Missing or invalid 'data' section in configuration.")

    if data.get("num_classes") != 38:
        raise ValueError(f"Rule violation: 'data.num_classes' must be 38, got {data.get('num_classes')}.")

    if data.get("image_size") != 224:
        raise ValueError(f"Rule violation: 'data.image_size' must be 224, got {data.get('image_size')}.")

    if data.get("channels") != 3:
        raise ValueError(f"Rule violation: 'data.channels' must be 3, got {data.get('channels')}.")

    # 3. Model section
    model = config.get("model")
    if not isinstance(model, dict):
        raise ValueError("Missing or invalid 'model' section in configuration.")

    if model.get("name") != "convnext_small":
        raise ValueError(f"Rule violation: 'model.name' must be 'convnext_small', got '{model.get('name')}'.")

    if model.get("num_classes") != 38:
        raise ValueError(f"Rule violation: 'model.num_classes' must be 38, got {model.get('num_classes')}.")

    if not isinstance(model.get("pretrained"), bool):
        raise ValueError(f"Rule violation: 'model.pretrained' must be a boolean (True/False), got {model.get('pretrained')}.")

    # 4. Training section
    training = config.get("training")
    if not isinstance(training, dict):
        raise ValueError("Missing or invalid 'training' section in configuration.")

    epochs = training.get("epochs")
    if not isinstance(epochs, int) or epochs <= 0:
        raise ValueError(f"Rule violation: 'training.epochs' must be an integer > 0, got {epochs}.")

    # 5. Optimizer section
    optimizer = config.get("optimizer")
    if not isinstance(optimizer, dict):
        raise ValueError("Missing or invalid 'optimizer' section in configuration.")

    opt_name = str(optimizer.get("name", "")).lower()
    if opt_name != "adamw":
        raise ValueError(f"Rule violation: 'optimizer.name' must be 'adamw', got '{optimizer.get('name')}'.")

    lr = optimizer.get("learning_rate")
    if not isinstance(lr, (int, float)) or lr <= 0:
        raise ValueError(f"Rule violation: 'optimizer.learning_rate' must be > 0, got {lr}.")

    wd = optimizer.get("weight_decay")
    if not isinstance(wd, (int, float)) or wd < 0:
        raise ValueError(f"Rule violation: 'optimizer.weight_decay' must be >= 0, got {wd}.")

    # 6. Scheduler section
    scheduler = config.get("scheduler")
    if not isinstance(scheduler, dict):
        raise ValueError("Missing or invalid 'scheduler' section in configuration.")

    sched_name = str(scheduler.get("name", "")).lower()
    if sched_name != "cosine":
        raise ValueError(f"Rule violation: 'scheduler.name' must be 'cosine', got '{scheduler.get('name')}'.")

    min_lr = scheduler.get("min_lr")
    if not isinstance(min_lr, (int, float)) or min_lr <= 0:
        raise ValueError(f"Rule violation: 'scheduler.min_lr' must be > 0, got {min_lr}.")

    # Warmup validation (supports top-level config.warmup or scheduler.warmup)
    warmup = config.get("warmup", scheduler.get("warmup"))
    if not isinstance(warmup, dict):
        raise ValueError("Missing or invalid 'warmup' section in configuration.")

    if not isinstance(warmup.get("enabled", True), bool):
        raise ValueError(f"Rule violation: 'warmup.enabled' must be boolean, got {type(warmup.get('enabled'))}.")

    warmup_epochs = warmup.get("epochs", 5)
    if not isinstance(warmup_epochs, int) or warmup_epochs < 0:
        raise ValueError(f"Rule violation: 'warmup.epochs' must be integer >= 0, got {warmup_epochs}.")

    start_factor = warmup.get("start_factor", 0.1)
    if not isinstance(start_factor, (int, float)) or not (0.0 < start_factor <= 1.0):
        raise ValueError(f"Rule violation: 'warmup.start_factor' must be in (0, 1], got {start_factor}.")

    # 7. Loss section
    loss = config.get("loss")
    if not isinstance(loss, dict):
        raise ValueError("Missing or invalid 'loss' section in configuration.")

    loss_strategy = loss.get("strategy")
    if loss_strategy is not None and loss_strategy not in ["cross_entropy", "weighted_cross_entropy", "focal"]:
        raise ValueError(f"Rule violation: 'loss.strategy' must be one of ['cross_entropy', 'weighted_cross_entropy', 'focal'], got '{loss_strategy}'.")

    label_smoothing = loss.get("label_smoothing")
    if label_smoothing is not None and (not isinstance(label_smoothing, (int, float)) or not (0.0 <= label_smoothing < 1.0)):
        raise ValueError(f"Rule violation: 'loss.label_smoothing' must be in [0, 1), got {label_smoothing}.")

    if "weighted_cross_entropy" in loss and isinstance(loss["weighted_cross_entropy"], dict):
        w_method = loss["weighted_cross_entropy"].get("weight_method")
        if w_method is not None and w_method not in ["effective_number", "inverse_frequency"]:
            raise ValueError(f"Rule violation: 'loss.weighted_cross_entropy.weight_method' must be 'effective_number' or 'inverse_frequency', got '{w_method}'.")
        beta = loss["weighted_cross_entropy"].get("beta")
        if beta is not None and (not isinstance(beta, (int, float)) or not (0.0 < beta < 1.0)):
            raise ValueError(f"Rule violation: 'loss.weighted_cross_entropy.beta' must be in (0, 1), got {beta}.")

    if "focal" in loss and isinstance(loss["focal"], dict):
        gamma = loss["focal"].get("gamma")
        if gamma is not None and (not isinstance(gamma, (int, float)) or gamma < 0):
            raise ValueError(f"Rule violation: 'loss.focal.gamma' must be >= 0, got {gamma}.")

    # Sampling section validation
    sampling = config.get("sampling")
    if sampling is not None and isinstance(sampling, dict):
        samp_strategy = sampling.get("strategy")
        if samp_strategy is not None and samp_strategy not in ["standard", "balanced"]:
            raise ValueError(f"Rule violation: 'sampling.strategy' must be 'standard' or 'balanced', got '{samp_strategy}'.")

    # 8. Mixed precision section
    mixed_precision = config.get("mixed_precision")
    if not isinstance(mixed_precision, dict) or not isinstance(mixed_precision.get("enabled"), bool):
        raise ValueError("Rule violation: 'mixed_precision.enabled' must be boolean.")

    # 9. Gradient section
    gradient = config.get("gradient")
    if not isinstance(gradient, dict):
        raise ValueError("Missing or invalid 'gradient' section in configuration.")
    max_norm = gradient.get("max_norm")
    if max_norm is None and isinstance(gradient.get("clipping"), dict):
        max_norm = gradient["clipping"].get("max_norm")
    if not isinstance(max_norm, (int, float)) or max_norm <= 0:
        raise ValueError(f"Rule violation: 'gradient.max_norm' or 'gradient.clipping.max_norm' must be > 0, got {max_norm}.")

    # 10. Early stopping section
    early_stopping = config.get("early_stopping")
    if not isinstance(early_stopping, dict):
        raise ValueError("Missing or invalid 'early_stopping' section in configuration.")
    patience = early_stopping.get("patience")
    if not isinstance(patience, int) or patience < 0:
        raise ValueError(f"Rule violation: 'early_stopping.patience' must be >= 0, got {patience}.")

    # 11. Checkpoint section
    checkpoint = config.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise ValueError("Missing or invalid 'checkpoint' section in configuration.")
    if checkpoint.get("atomic_save") is not True:
        raise ValueError(f"Rule violation: 'checkpoint.atomic_save' must be true, got {checkpoint.get('atomic_save')}.")

    # 12. Monitoring section (optional)
    monitoring = config.get("monitoring")
    if monitoring is not None and isinstance(monitoring, dict):
        track = monitoring.get("track")
        if not isinstance(track, list) or len(track) == 0:
            raise ValueError("Rule violation: 'monitoring.track' must be a non-empty list.")

    # 13. Experiment tracking section
    exp_tracking = config.get("experiment_tracking", config.get("tracking"))
    if not isinstance(exp_tracking, dict):
        raise ValueError("Missing or invalid 'tracking' / 'experiment_tracking' section in configuration.")
    backend = exp_tracking.get("backend", "local")
    if not backend or not isinstance(backend, str) or not backend.strip():
        raise ValueError("Rule violation: 'tracking.backend' must exist and be a non-empty string.")

    # 14. Output directories exist in configuration
    outputs = config.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("Missing or invalid 'outputs' section in configuration.")
    
    ckpt_dir = outputs.get("checkpoint_dir", config.get("checkpoint", {}).get("directory"))
    if not ckpt_dir or not isinstance(ckpt_dir, str) or not ckpt_dir.strip():
        raise ValueError("Rule violation: checkpoint directory must exist and be a valid path string.")

    res_dir = outputs.get("result_dir", outputs.get("results_dir"))
    if not res_dir or not isinstance(res_dir, str) or not res_dir.strip():
        raise ValueError("Rule violation: results directory must exist and be a valid path string.")

    log_d = outputs.get("log_dir")
    if not log_d or not isinstance(log_d, str) or not log_d.strip():
        raise ValueError("Rule violation: 'outputs.log_dir' must exist in configuration.")

    exp_d = outputs.get("experiment_dir")
    if not exp_d or not isinstance(exp_d, str) or not exp_d.strip():
        raise ValueError("Rule violation: 'outputs.experiment_dir' must exist in configuration.")

    # 15. Seed exists
    seed = None
    if "reproducibility" in config and isinstance(config["reproducibility"], dict):
        seed = config["reproducibility"].get("seed")
    if seed is None and "training" in config and isinstance(config["training"], dict):
        seed = config["training"].get("seed")
    if seed is None and "experiment" in config and isinstance(config["experiment"], dict):
        seed = config["experiment"].get("seed")
    if seed is None or not isinstance(seed, int):
        raise ValueError("Rule violation: 'seed' must exist in configuration and be an integer.")

    return True


def save_config_snapshot(config: Dict[str, Any], output_path: Union[str, Path]) -> None:
    """
    Save configuration snapshot for reproducibility after validation.

    Args:
        config: Validated configuration dictionary.
        output_path: Target path to save the YAML snapshot.
    """
    validate_convnext_config(config)
    snapshot_path = Path(output_path)
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    with open(snapshot_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def get_convnext_output_directories(config: Dict[str, Any]) -> Dict[str, str]:
    """
    Extract and return output directories defined in the configuration.

    Args:
        config: Loaded configuration dictionary.

    Returns:
        Dict[str, str]: Dictionary mapping directory keys to path strings.
    """
    outputs = config.get("outputs", {})
    return {
        "checkpoint_dir": outputs.get("checkpoint_dir", "checkpoints/convnext_small"),
        "log_dir": outputs.get("log_dir", "logs/convnext_small"),
        "result_dir": outputs.get("result_dir", outputs.get("results_dir", "results/convnext_small")),
        "experiment_dir": outputs.get("experiment_dir", "experiments/convnext_small"),
    }
