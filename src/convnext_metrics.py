"""
ConvNeXt-Small Comprehensive Evaluation Metrics, Diagnostics & Visualization (Modules 5 & 6).

Provides:
- Multi-class Accuracy, Top-1 and Top-5 Accuracy
- Per-class Precision, Recall, F1, Support, and Not-Evaluated tracking
- Macro and Weighted Metrics (Strict zero-support handling: excluded from macro averages)
- 38x38 Confusion Matrix computation & High-Resolution visualization
- Multiclass One-vs-Rest AUROC & ROC curve visualization
- Multiclass One-vs-Rest AUPRC & Precision-Recall curve visualization
- Expected Calibration Error (ECE 15-bins) & Reliability Diagram
- Class Imbalance Analysis (support distributions, ratio, minority/majority, worst/best F1)
- Dedicated Healthy-Class performance analysis
- 4-panel Training curve visualization (Module 5)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def calculate_accuracy(preds: np.ndarray, targets: np.ndarray) -> float:
    """Calculate multi-class accuracy percentage (0.0 - 100.0)."""
    if len(targets) == 0:
        return 0.0
    preds_arr = np.asarray(preds)
    targets_arr = np.asarray(targets)
    correct = np.sum(preds_arr == targets_arr)
    return float((correct / len(targets_arr)) * 100.0)


def calculate_top1_accuracy(
    preds: Union[np.ndarray, Sequence[int]],
    targets: Union[np.ndarray, Sequence[int]],
) -> Tuple[float, float]:
    """
    Calculate Top-1 Accuracy.
    Returns: (top1_fraction, top1_percentage)
    """
    p_arr = np.asarray(preds, dtype=np.int64)
    t_arr = np.asarray(targets, dtype=np.int64)
    if len(t_arr) == 0:
        return 0.0, 0.0
    correct = int(np.sum(p_arr == t_arr))
    fraction = float(correct / len(t_arr))
    percentage = float(fraction * 100.0)
    return round(fraction, 6), round(percentage, 4)


def calculate_top5_accuracy(
    probs: np.ndarray,
    targets: Union[np.ndarray, Sequence[int]],
    k: int = 5,
) -> Tuple[float, float]:
    """
    Calculate Top-5 Accuracy.
    For each sample: checks if true target is within top k highest-probability predictions.
    Returns: (top5_fraction, top5_percentage)
    """
    probs_arr = np.asarray(probs, dtype=np.float32)
    t_arr = np.asarray(targets, dtype=np.int64)
    if len(t_arr) == 0:
        return 0.0, 0.0

    k = min(k, probs_arr.shape[1])
    # Top-k indices per row
    top_k_preds = np.argpartition(-probs_arr, k, axis=1)[:, :k]

    # Check match per row
    matches = 0
    for i, target in enumerate(t_arr):
        if target in top_k_preds[i]:
            matches += 1

    fraction = float(matches / len(t_arr))
    percentage = float(fraction * 100.0)
    return round(fraction, 6), round(percentage, 4)


def calculate_precision_macro(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 38,
    zero_division: float = 0.0,
) -> float:
    """Calculate macro-averaged multi-class precision (0.0 - 1.0) with zero division default."""
    precisions = []
    p_arr = np.asarray(preds)
    t_arr = np.asarray(targets)
    for c in range(num_classes):
        tp = np.sum((p_arr == c) & (t_arr == c))
        fp = np.sum((p_arr == c) & (t_arr != c))
        if (tp + fp) == 0:
            precisions.append(zero_division)
        else:
            precisions.append(tp / (tp + fp))
    return float(np.mean(precisions)) if precisions else 0.0


def calculate_recall_macro(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 38,
    zero_division: float = 0.0,
) -> float:
    """Calculate macro-averaged multi-class recall (0.0 - 1.0) with zero division default."""
    recalls = []
    p_arr = np.asarray(preds)
    t_arr = np.asarray(targets)
    for c in range(num_classes):
        tp = np.sum((p_arr == c) & (t_arr == c))
        fn = np.sum((p_arr != c) & (t_arr == c))
        if (tp + fn) == 0:
            recalls.append(zero_division)
        else:
            recalls.append(tp / (tp + fn))
    return float(np.mean(recalls)) if recalls else 0.0


def calculate_f1_macro(
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 38,
    zero_division: float = 0.0,
) -> float:
    """Calculate macro-averaged multi-class F1-score (0.0 - 1.0) with zero division default."""
    f1_scores = []
    p_arr = np.asarray(preds)
    t_arr = np.asarray(targets)
    for c in range(num_classes):
        tp = np.sum((p_arr == c) & (t_arr == c))
        fp = np.sum((p_arr == c) & (t_arr != c))
        fn = np.sum((p_arr != c) & (t_arr == c))
        denominator = (2 * tp) + fp + fn
        if denominator == 0:
            f1_scores.append(zero_division)
        else:
            f1_scores.append((2 * tp) / denominator)
    return float(np.mean(f1_scores)) if f1_scores else 0.0


def compute_classification_metrics(
    preds: Union[np.ndarray, Sequence[int]],
    targets: Union[np.ndarray, Sequence[int]],
    num_classes: int = 38,
) -> Dict[str, float]:
    """Compute basic dictionary of classification metrics (Module 5 compatible)."""
    p_arr = np.asarray(preds, dtype=np.int64)
    t_arr = np.asarray(targets, dtype=np.int64)

    acc = calculate_accuracy(p_arr, t_arr)
    prec = calculate_precision_macro(p_arr, t_arr, num_classes=num_classes, zero_division=0.0)
    rec = calculate_recall_macro(p_arr, t_arr, num_classes=num_classes, zero_division=0.0)
    f1 = calculate_f1_macro(p_arr, t_arr, num_classes=num_classes, zero_division=0.0)

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(prec, 4),
        "recall_macro": round(rec, 4),
        "f1_macro": round(f1, 4),
    }


def calculate_per_class_metrics(
    preds: Union[np.ndarray, Sequence[int]],
    targets: Union[np.ndarray, Sequence[int]],
    num_classes: int = 38,
    class_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Calculate full per-class metrics table for ALL num_classes classes.
    STRICT INTEGRITY: If support == 0:
    - precision = None
    - recall = None
    - f1_score = None
    - not_evaluated = True
    """
    p_arr = np.asarray(preds, dtype=np.int64)
    t_arr = np.asarray(targets, dtype=np.int64)

    if class_names is None:
        class_names = [f"Class_{i}" for i in range(num_classes)]

    per_class_rows: List[Dict[str, Any]] = []

    for c in range(num_classes):
        c_name = class_names[c] if c < len(class_names) else f"Class_{c}"
        tp = int(np.sum((p_arr == c) & (t_arr == c)))
        fp = int(np.sum((p_arr == c) & (t_arr != c)))
        fn = int(np.sum((p_arr != c) & (t_arr == c)))
        support = int(np.sum(t_arr == c))

        if support == 0:
            per_class_rows.append({
                "class_index": c,
                "class_name": c_name,
                "support": 0,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "not_evaluated": True,
            })
        else:
            prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            f1 = float((2 * prec * rec) / (prec + rec)) if (prec + rec) > 0 else 0.0

            per_class_rows.append({
                "class_index": c,
                "class_name": c_name,
                "support": support,
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1_score": round(f1, 6),
                "not_evaluated": False,
            })

    return per_class_rows


def calculate_macro_and_weighted_metrics(
    per_class_metrics: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compute macro and weighted metrics strictly using evaluated classes (support > 0).
    Zero-support classes MUST NOT contribute to macro metrics.
    """
    evaluated = [
        m for m in per_class_metrics
        if not m.get("not_evaluated", False)
        and m.get("precision") is not None
        and m.get("recall") is not None
        and m.get("f1_score") is not None
    ]

    total_classes = len(per_class_metrics)
    evaluated_classes_count = len(evaluated)
    zero_support_classes_count = total_classes - evaluated_classes_count

    if evaluated_classes_count == 0:
        return {
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "weighted_precision": None,
            "weighted_recall": None,
            "weighted_f1": None,
            "evaluated_classes_count": 0,
            "zero_support_classes_count": zero_support_classes_count,
        }

    macro_prec = float(np.mean([m["precision"] for m in evaluated]))
    macro_rec = float(np.mean([m["recall"] for m in evaluated]))
    macro_f1 = float(np.mean([m["f1_score"] for m in evaluated]))

    total_eval_support = sum(m["support"] for m in evaluated)
    if total_eval_support > 0:
        weighted_prec = float(sum(m["precision"] * m["support"] for m in evaluated) / total_eval_support)
        weighted_rec = float(sum(m["recall"] * m["support"] for m in evaluated) / total_eval_support)
        weighted_f1 = float(sum(m["f1_score"] * m["support"] for m in evaluated) / total_eval_support)
    else:
        weighted_prec, weighted_rec, weighted_f1 = None, None, None

    return {
        "macro_precision": round(macro_prec, 6) if macro_prec is not None else None,
        "macro_recall": round(macro_rec, 6) if macro_rec is not None else None,
        "macro_f1": round(macro_f1, 6) if macro_f1 is not None else None,
        "weighted_precision": round(weighted_prec, 6) if weighted_prec is not None else None,
        "weighted_recall": round(weighted_rec, 6) if weighted_rec is not None else None,
        "weighted_f1": round(weighted_f1, 6) if weighted_f1 is not None else None,
        "evaluated_classes_count": evaluated_classes_count,
        "zero_support_classes_count": zero_support_classes_count,
    }


def calculate_confusion_matrix(
    preds: Union[np.ndarray, Sequence[int]],
    targets: Union[np.ndarray, Sequence[int]],
    num_classes: int = 38,
) -> np.ndarray:
    """
    Generate 38 x 38 Confusion Matrix.
    Rows: True class
    Columns: Predicted class
    """
    p_arr = np.asarray(preds, dtype=np.int64)
    t_arr = np.asarray(targets, dtype=np.int64)

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(t_arr, p_arr):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: Union[str, Path],
) -> Path:
    """
    Generate high-resolution (38x38) readable confusion matrix heatmap visualization.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    num_classes = len(class_names)
    fig, ax = plt.subplots(figsize=(22, 18), dpi=150)

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Sample Count", rotation=270, labelpad=15, fontsize=12)

    ax.set(
        xticks=np.arange(num_classes),
        yticks=np.arange(num_classes),
        xticklabels=class_names,
        yticklabels=class_names,
        title="ConvNeXt-Small 38-Class Confusion Matrix (Test Evaluation)",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    ax.set_title("ConvNeXt-Small 38-Class Confusion Matrix (Test Evaluation)", fontsize=16, fontweight="bold", pad=20)
    ax.set_xlabel("Predicted Label", fontsize=14, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Label", fontsize=14, fontweight="bold", labelpad=10)

    plt.setp(ax.get_xticklabels(), rotation=90, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)

    # Annotate values inside cells
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(num_classes):
        for j in range(num_classes):
            val = cm[i, j]
            if val > 0:
                ax.text(
                    j, i, f"{val}",
                    ha="center", va="center",
                    color="white" if val > thresh else "black",
                    fontsize=6 if num_classes > 20 else 8,
                )

    fig.tight_layout()
    fig.savefig(out_p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_p


def calculate_multiclass_auroc(
    probs: np.ndarray,
    targets: Union[np.ndarray, Sequence[int]],
    num_classes: int = 38,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Calculate multiclass One-vs-Rest AUROC.
    STRICT INTEGRITY: If class has 0 positives or 0 negatives:
    - per_class_auroc = None
    - auroc_valid = False
    Macro AUROC is calculated strictly over valid classes.
    """
    probs_arr = np.asarray(probs, dtype=np.float32)
    t_arr = np.asarray(targets, dtype=np.int64)

    if class_names is None:
        class_names = [f"Class_{i}" for i in range(num_classes)]

    per_class_auroc: Dict[int, Optional[float]] = {}
    auroc_valid: Dict[int, bool] = {}
    fpr_dict: Dict[int, List[float]] = {}
    tpr_dict: Dict[int, List[float]] = {}
    supports: Dict[int, int] = {}

    for c in range(num_classes):
        binary_y = (t_arr == c).astype(np.int64)
        positives = int(np.sum(binary_y))
        negatives = len(binary_y) - positives
        supports[c] = positives

        if positives == 0 or negatives == 0:
            per_class_auroc[c] = None
            auroc_valid[c] = False
            fpr_dict[c] = [0.0, 1.0]
            tpr_dict[c] = [0.0, 1.0]
            continue

        scores = probs_arr[:, c]
        # Sort descending
        desc_order = np.argsort(-scores)
        y_sorted = binary_y[desc_order]
        scores_sorted = scores[desc_order]

        # Calculate exact ROC curve points
        distinct_indices = np.where(np.diff(scores_sorted))[0]
        threshold_indices = np.r_[distinct_indices, y_sorted.size - 1]

        tps = np.cumsum(y_sorted)[threshold_indices]
        fps = np.cumsum(1 - y_sorted)[threshold_indices]

        tpr = np.r_[0.0, tps / positives]
        fpr = np.r_[0.0, fps / negatives]

        # Area via trapezoidal rule
        area = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
        area = max(0.0, min(1.0, area))

        per_class_auroc[c] = round(area, 6)
        auroc_valid[c] = True
        fpr_dict[c] = [round(float(v), 6) for v in fpr]
        tpr_dict[c] = [round(float(v), 6) for v in tpr]

    valid_aurocs = [per_class_auroc[c] for c in range(num_classes) if auroc_valid[c] and per_class_auroc[c] is not None]
    macro_auroc = round(float(np.mean(valid_aurocs)), 6) if valid_aurocs else None

    # Weighted AUROC
    valid_supports = [supports[c] for c in range(num_classes) if auroc_valid[c]]
    total_valid_support = sum(valid_supports)
    if total_valid_support > 0 and valid_aurocs:
        weighted_auroc = round(
            float(sum(per_class_auroc[c] * supports[c] for c in range(num_classes) if auroc_valid[c]) / total_valid_support),
            6,
        )
    else:
        weighted_auroc = None

    return {
        "macro_auroc": macro_auroc,
        "weighted_auroc": weighted_auroc,
        "per_class_auroc": per_class_auroc,
        "auroc_valid": auroc_valid,
        "fpr_dict": fpr_dict,
        "tpr_dict": tpr_dict,
        "valid_classes_count": len(valid_aurocs),
        "invalid_classes_count": num_classes - len(valid_aurocs),
    }


def plot_roc_curves(
    auroc_result: Dict[str, Any],
    class_names: List[str],
    output_path: Union[str, Path],
    max_classes_to_plot: int = 15,
) -> Path:
    """
    Generate multiclass One-vs-Rest ROC curve plot.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 9), dpi=150)

    # Plot diagonal reference line
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Guess (AUC = 0.50)")

    fpr_dict = auroc_result.get("fpr_dict", {})
    tpr_dict = auroc_result.get("tpr_dict", {})
    per_class_auroc = auroc_result.get("per_class_auroc", {})
    auroc_valid = auroc_result.get("auroc_valid", {})
    macro_auroc = auroc_result.get("macro_auroc")

    valid_indices = [c for c in range(len(class_names)) if auroc_valid.get(c, False)]

    # Plot subset or all classes
    for c in valid_indices[:max_classes_to_plot]:
        c_name = class_names[c]
        auc_val = per_class_auroc.get(c)
        auc_str = f"{auc_val:.4f}" if auc_val is not None else "N/A"
        ax.plot(fpr_dict[c], tpr_dict[c], lw=1.2, alpha=0.7, label=f"{c_name} (AUC={auc_str})")

    if macro_auroc is not None:
        ax.plot(
            [0, 0, 1], [0, 1, 1], "r-", lw=2.5,
            label=f"Macro-Average OvR AUROC ({macro_auroc:.4f})",
        )

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12, fontweight="bold")
    ax.set_title("ConvNeXt-Small Multiclass One-vs-Rest ROC Curves", fontsize=14, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)

    fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_p


def calculate_multiclass_auprc(
    probs: np.ndarray,
    targets: Union[np.ndarray, Sequence[int]],
    num_classes: int = 38,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Calculate multiclass One-vs-Rest AUPRC (Average Precision).
    STRICT INTEGRITY: If class has 0 positive samples:
    - per_class_auprc = None
    - auprc_valid = False
    Macro AUPRC uses valid classes only.
    """
    probs_arr = np.asarray(probs, dtype=np.float32)
    t_arr = np.asarray(targets, dtype=np.int64)

    if class_names is None:
        class_names = [f"Class_{i}" for i in range(num_classes)]

    per_class_auprc: Dict[int, Optional[float]] = {}
    auprc_valid: Dict[int, bool] = {}
    precision_curves: Dict[int, List[float]] = {}
    recall_curves: Dict[int, List[float]] = {}

    for c in range(num_classes):
        binary_y = (t_arr == c).astype(np.int64)
        positives = int(np.sum(binary_y))

        if positives == 0:
            per_class_auprc[c] = None
            auprc_valid[c] = False
            precision_curves[c] = [1.0, 0.0]
            recall_curves[c] = [0.0, 1.0]
            continue

        scores = probs_arr[:, c]
        desc_order = np.argsort(-scores)
        y_sorted = binary_y[desc_order]
        scores_sorted = scores[desc_order]

        distinct_indices = np.where(np.diff(scores_sorted))[0]
        threshold_indices = np.r_[distinct_indices, y_sorted.size - 1]

        tps = np.cumsum(y_sorted)[threshold_indices]
        fps = np.cumsum(1 - y_sorted)[threshold_indices]

        precision = tps / (tps + fps)
        recall = tps / positives

        # Prepend initial point: precision=1, recall=0
        precision_curve = np.r_[1.0, precision]
        recall_curve = np.r_[0.0, recall]

        # Calculate Average Precision (area under step PR curve)
        # AP = sum((R_k - R_{k-1}) * P_k)
        r_diff = np.diff(recall_curve)
        ap = float(np.sum(r_diff * precision_curve[1:]))
        ap = max(0.0, min(1.0, ap))

        per_class_auprc[c] = round(ap, 6)
        auprc_valid[c] = True
        precision_curves[c] = [round(float(v), 6) for v in precision_curve]
        recall_curves[c] = [round(float(v), 6) for v in recall_curve]

    valid_auprcs = [per_class_auprc[c] for c in range(num_classes) if auprc_valid[c] and per_class_auprc[c] is not None]
    macro_auprc = round(float(np.mean(valid_auprcs)), 6) if valid_auprcs else None

    return {
        "macro_auprc": macro_auprc,
        "per_class_auprc": per_class_auprc,
        "auprc_valid": auprc_valid,
        "precision_curves": precision_curves,
        "recall_curves": recall_curves,
        "valid_classes_count": len(valid_auprcs),
        "invalid_classes_count": num_classes - len(valid_auprcs),
    }


def plot_precision_recall_curves(
    auprc_result: Dict[str, Any],
    class_names: List[str],
    output_path: Union[str, Path],
    max_classes_to_plot: int = 15,
) -> Path:
    """
    Generate multiclass One-vs-Rest Precision-Recall curve plot.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 9), dpi=150)

    recall_curves = auprc_result.get("recall_curves", {})
    precision_curves = auprc_result.get("precision_curves", {})
    per_class_auprc = auprc_result.get("per_class_auprc", {})
    auprc_valid = auprc_result.get("auprc_valid", {})
    macro_auprc = auprc_result.get("macro_auprc")

    valid_indices = [c for c in range(len(class_names)) if auprc_valid.get(c, False)]

    for c in valid_indices[:max_classes_to_plot]:
        c_name = class_names[c]
        ap_val = per_class_auprc.get(c)
        ap_str = f"{ap_val:.4f}" if ap_val is not None else "N/A"
        ax.plot(recall_curves[c], precision_curves[c], lw=1.2, alpha=0.7, label=f"{c_name} (AUPRC={ap_str})")

    if macro_auprc is not None:
        ax.axhline(macro_auprc, color="r", linestyle="--", lw=2, label=f"Macro-Average AUPRC ({macro_auprc:.4f})")

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("Recall", fontsize=12, fontweight="bold")
    ax.set_ylabel("Precision", fontsize=12, fontweight="bold")
    ax.set_title("ConvNeXt-Small Multiclass One-vs-Rest Precision-Recall Curves", fontsize=14, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)

    fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_p


def calculate_expected_calibration_error(
    probs: np.ndarray,
    targets: Union[np.ndarray, Sequence[int]],
    num_bins: int = 15,
) -> Dict[str, Any]:
    """
    Calculate Expected Calibration Error (ECE) using 15 equal-width bins.
    Formula: ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|
    """
    probs_arr = np.asarray(probs, dtype=np.float32)
    t_arr = np.asarray(targets, dtype=np.int64)
    n_samples = len(t_arr)

    if n_samples == 0:
        return {
            "ece": 0.0,
            "ece_15_bins": 0.0,
            "mean_confidence": 0.0,
            "bin_edges": [],
            "bin_accuracies": [],
            "bin_confidences": [],
            "bin_counts": [],
            "num_bins": num_bins,
        }

    confidences = np.max(probs_arr, axis=1)
    preds = np.argmax(probs_arr, axis=1)
    accuracies = (preds == t_arr).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    bin_accuracies: List[float] = []
    bin_confidences: List[float] = []
    bin_counts: List[int] = []

    ece = 0.0

    for b in range(num_bins):
        low = bin_edges[b]
        high = bin_edges[b + 1]

        if b == num_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)

        count = int(np.sum(mask))
        bin_counts.append(count)

        if count > 0:
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (count / n_samples) * abs(bin_acc - bin_conf)
        else:
            bin_acc = 0.0
            bin_conf = float((low + high) / 2.0)

        bin_accuracies.append(round(bin_acc, 6))
        bin_confidences.append(round(bin_conf, 6))

    mean_conf = float(np.mean(confidences))

    return {
        "ece": round(float(ece), 6),
        "ece_15_bins": round(float(ece), 6),
        "mean_confidence": round(mean_conf, 6),
        "bin_edges": [round(float(x), 4) for x in bin_edges],
        "bin_accuracies": bin_accuracies,
        "bin_confidences": bin_confidences,
        "bin_counts": bin_counts,
        "num_bins": num_bins,
    }


def plot_calibration_reliability_diagram(
    ece_data: Dict[str, Any],
    output_path: Union[str, Path],
) -> Path:
    """
    Generate Reliability Diagram (Confidence vs Accuracy) and Sample Count Histogram.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 10), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    plt.subplots_adjust(hspace=0.1)

    bin_edges = np.array(ece_data["bin_edges"])
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    bin_widths = np.diff(bin_edges)
    bin_accs = np.array(ece_data["bin_accuracies"])
    bin_confs = np.array(ece_data["bin_confidences"])
    bin_counts = np.array(ece_data["bin_counts"])
    ece_val = ece_data.get("ece", 0.0)

    # 1. Top Panel: Reliability Diagram
    ax1.plot([0, 1], [0, 1], "k--", lw=2, label="Perfect Calibration (y = x)")
    ax1.bar(
        bin_centers, bin_accs, width=bin_widths * 0.9, alpha=0.7,
        color="royalblue", edgecolor="black", label="Bin Accuracy",
    )
    # Gap visualization
    for c_center, width, acc, conf, count in zip(bin_centers, bin_widths, bin_accs, bin_confs, bin_counts):
        if count > 0:
            ax1.bar(
                c_center, abs(acc - conf), bottom=min(acc, conf),
                width=width * 0.9, color="crimson", alpha=0.3, hatch="//",
            )

    ax1.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
    ax1.set_ylim([0.0, 1.05])
    ax1.set_title(f"ConvNeXt-Small Reliability Diagram (ECE = {ece_val:.4f})", fontsize=14, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=10)

    # 2. Bottom Panel: Bin Counts
    ax2.bar(
        bin_centers, bin_counts, width=bin_widths * 0.9,
        color="darkslategray", alpha=0.75, edgecolor="black",
    )
    ax2.set_xlabel("Confidence", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Sample Count", fontsize=11, fontweight="bold")
    ax2.set_xlim([0.0, 1.0])
    ax2.grid(True, linestyle="--", alpha=0.5)

    fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_p


def analyze_class_imbalance_metrics(
    per_class_metrics: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Perform deep class-imbalance analysis on test set evaluation metrics.
    """
    supports = [m["support"] for m in per_class_metrics]
    evaluated = [m for m in per_class_metrics if not m.get("not_evaluated", False)]

    min_support = int(min(supports)) if supports else 0
    max_support = int(max(supports)) if supports else 0
    mean_support = float(np.mean(supports)) if supports else 0.0
    median_support = float(np.median(supports)) if supports else 0.0
    support_ratio = float(max_support / min_support) if min_support > 0 else float("inf")

    minority_classes = [m["class_name"] for m in per_class_metrics if m["support"] < median_support]
    majority_classes = [m["class_name"] for m in per_class_metrics if m["support"] >= median_support]

    sorted_by_f1 = sorted(
        evaluated,
        key=lambda x: (x["f1_score"] if x["f1_score"] is not None else -1.0),
    )

    worst_f1_classes = [
        {"class_name": m["class_name"], "f1_score": m["f1_score"], "support": m["support"]}
        for m in sorted_by_f1[:5]
    ]
    best_f1_classes = [
        {"class_name": m["class_name"], "f1_score": m["f1_score"], "support": m["support"]}
        for m in sorted_by_f1[-5:][::-1]
    ]

    zero_recall_classes = [
        m["class_name"] for m in evaluated if m["recall"] is not None and m["recall"] == 0.0
    ]
    zero_f1_classes = [
        m["class_name"] for m in evaluated if m["f1_score"] is not None and m["f1_score"] == 0.0
    ]

    return {
        "min_support": min_support,
        "max_support": max_support,
        "mean_support": round(mean_support, 2),
        "median_support": round(median_support, 2),
        "support_ratio": round(support_ratio, 2) if support_ratio != float("inf") else "inf",
        "minority_classes": minority_classes,
        "majority_classes": majority_classes,
        "worst_f1_classes": worst_f1_classes,
        "best_f1_classes": best_f1_classes,
        "zero_recall_classes": zero_recall_classes,
        "zero_f1_classes": zero_f1_classes,
    }


def analyze_healthy_classes(
    per_class_metrics: List[Dict[str, Any]],
    output_csv_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Filter and analyze plant 'healthy' classes performance.
    """
    healthy_metrics = [
        m for m in per_class_metrics
        if "healthy" in m.get("class_name", "").lower()
    ]

    healthy_classes_present = len(healthy_metrics) > 0

    rows = []
    for m in healthy_metrics:
        rows.append({
            "class_index": m["class_index"],
            "class_name": m["class_name"],
            "support": m["support"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "not_evaluated": m.get("not_evaluated", False),
        })

    df = pd.DataFrame(rows)
    if len(df) == 0:
        df = pd.DataFrame(columns=["class_index", "class_name", "support", "precision", "recall", "f1_score", "not_evaluated"])

    if output_csv_path is not None:
        out_p = Path(output_csv_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, index=False)

    evaluated_healthy = [m for m in healthy_metrics if not m.get("not_evaluated", False) and m["f1_score"] is not None]
    mean_f1 = float(np.mean([m["f1_score"] for m in evaluated_healthy])) if evaluated_healthy else None

    stats = {
        "healthy_classes_present": healthy_classes_present,
        "healthy_classes_count": len(healthy_metrics),
        "total_healthy_support": sum(m["support"] for m in healthy_metrics),
        "mean_healthy_f1": round(mean_f1, 6) if mean_f1 is not None else None,
    }

    return df, stats


def visualize_training_curves(
    history: Dict[str, List[Any]],
    output_path: Union[str, Path] = "results/convnext_small/training_curves.png",
) -> Path:
    """
    Generate 4-panel training curve visualization (Module 5):
    1. Loss (Train vs Val)
    2. Accuracy (Train vs Val)
    3. Validation Macro F1
    4. Learning Rate Schedule
    Handles empty, single-epoch, and multi-epoch histories safely.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    epochs = history.get("epoch", [])
    if len(epochs) == 0:
        epochs = [1]
        t_loss = [0.0]
        v_loss = [0.0]
        t_acc = [0.0]
        v_acc = [0.0]
        v_f1 = [0.0]
        lr = [0.0]
    else:
        t_loss = history.get("train_loss", [0.0] * len(epochs))
        v_loss = history.get("val_loss", [0.0] * len(epochs))
        t_acc = history.get("train_accuracy", [0.0] * len(epochs))
        v_acc = history.get("val_accuracy", [0.0] * len(epochs))
        v_f1 = history.get("val_f1_macro", [0.0] * len(epochs))
        lr = history.get("learning_rate", [0.0] * len(epochs))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    plt.subplots_adjust(hspace=0.3, wspace=0.25)

    # 1. Loss Panel
    ax1 = axes[0, 0]
    ax1.plot(epochs, t_loss, "b-o", label="Train Loss", linewidth=2, markersize=4)
    ax1.plot(epochs, v_loss, "r-s", label="Val Loss", linewidth=2, markersize=4)
    ax1.set_title("Training & Validation Loss", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="upper right")

    # 2. Accuracy Panel
    ax2 = axes[0, 1]
    ax2.plot(epochs, t_acc, "b-o", label="Train Acc (%)", linewidth=2, markersize=4)
    ax2.plot(epochs, v_acc, "g-^", label="Val Acc (%)", linewidth=2, markersize=4)
    ax2.set_title("Training & Validation Accuracy", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="lower right")

    # 3. Macro F1 Panel
    ax3 = axes[1, 0]
    ax3.plot(epochs, v_f1, "m-d", label="Val Macro F1", linewidth=2, markersize=4)
    ax3.set_title("Validation Macro F1-Score", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("F1-Score (0-1)")
    ax3.grid(True, linestyle="--", alpha=0.6)
    ax3.legend(loc="lower right")

    # 4. Learning Rate Panel
    ax4 = axes[1, 1]
    ax4.plot(epochs, lr, "k-p", label="Learning Rate", linewidth=2, markersize=4)
    ax4.set_title("Learning Rate Schedule (Warmup + Cosine)", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("LR")
    if any(isinstance(v, (int, float)) and v > 0 for v in lr):
        ax4.set_yscale("log")
    ax4.grid(True, linestyle="--", alpha=0.6)
    ax4.legend(loc="upper right")

    plt.suptitle("ConvNeXt-Small (38 Classes) Training Diagnostics", fontsize=14, fontweight="bold", y=0.98)
    fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return out_p
