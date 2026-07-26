"""
DocVision-AI: Evaluation Module
==================================
Computes a comprehensive suite of metrics for the document extraction task,
generates per-field breakdowns, robustness curves across image distortions,
and publication-quality matplotlib plots.

Metrics computed:
  - Per-field accuracy
  - Overall accuracy
  - Exact-match accuracy
  - Macro / Weighted Precision, Recall, F1
  - Classification report (sklearn)
  - Robustness curves across 11 distortion types
  - Comparison plots between base and fine-tuned models
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

matplotlib.use("Agg")  # Non-interactive backend for server environments

from src.utils import (
    EXTRACTION_FIELDS,
    compute_exact_match,
    compute_field_accuracy,
    compute_precision_recall_f1,
    ensure_dir,
    get_logger,
    load_yaml_config,
    normalize_field_value,
    parse_json_output,
    save_json,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Plotting Styles
# ---------------------------------------------------------------------------

PALETTE = {
    "primary": "#4F8EF7",
    "secondary": "#F76C6C",
    "accent": "#2ECC71",
    "warning": "#F39C12",
    "neutral": "#95A5A6",
    "dark": "#2C3E50",
    "light_bg": "#F8F9FA",
}

FIELD_COLORS = [
    "#4F8EF7", "#F76C6C", "#2ECC71", "#F39C12",
    "#9B59B6", "#1ABC9C", "#E74C3C", "#3498DB",
]


def _set_style() -> None:
    """Apply consistent matplotlib style for publication-quality figures."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#F8F9FA",
        "axes.edgecolor": "#CCCCCC",
        "axes.grid": True,
        "grid.color": "#E0E0E0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "patch.edgecolor": "none",
    })


# ---------------------------------------------------------------------------
# Core Evaluation
# ---------------------------------------------------------------------------


def evaluate_predictions(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    fields: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute the full evaluation suite on a list of predictions vs. ground truths.

    Args:
        predictions: List of extracted field dictionaries.
        ground_truths: List of ground-truth field dictionaries.
        fields: Fields to evaluate (default: all EXTRACTION_FIELDS).

    Returns:
        Comprehensive metrics dictionary.
    """
    if fields is None:
        fields = EXTRACTION_FIELDS

    field_acc = compute_field_accuracy(predictions, ground_truths, fields)
    exact_match = compute_exact_match(predictions, ground_truths, fields)
    prf = compute_precision_recall_f1(predictions, ground_truths, fields)

    # Sklearn classification report (binary correct/incorrect per field)
    binary_preds = []
    binary_true = []
    for pred, gt in zip(predictions, ground_truths):
        for field in fields:
            binary_true.append(normalize_field_value(gt.get(field)) or "NULL")
            binary_preds.append(normalize_field_value(pred.get(field)) or "NULL")

    results: Dict[str, Any] = {
        "field_accuracy": field_acc,
        "overall_accuracy": field_acc.get("overall", 0.0),
        "exact_match": exact_match,
        "precision": prf["precision"],
        "recall": prf["recall"],
        "macro_f1": prf["f1"],
        "num_samples": len(predictions),
    }
    logger.info(
        "Evaluation complete | n=%d | overall_acc=%.4f | exact_match=%.4f | macro_f1=%.4f",
        len(predictions), results["overall_accuracy"], exact_match, prf["f1"],
    )
    return results


def evaluate_robustness(
    inference_fn: Any,
    test_samples: List[Any],
    distortions: List[Dict[str, Any]],
    fields: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate model accuracy across multiple image distortion types.

    Args:
        inference_fn: Callable that accepts a PIL image and returns an extraction dict.
        test_samples: List of :class:`DocumentSample` objects.
        distortions: List of distortion config dicts (from data_config.yaml).
        fields: Fields to evaluate.

    Returns:
        Dictionary mapping distortion name → metrics dict.
    """
    from src.dataset import apply_distortion

    if fields is None:
        fields = EXTRACTION_FIELDS

    results: Dict[str, Dict[str, float]] = {}
    for dist_cfg in distortions:
        dist_name = dist_cfg["name"]
        dist_params = dist_cfg.get("params", {})
        logger.info("Evaluating robustness: distortion=%s", dist_name)

        preds, gts = [], []
        for sample in test_samples:
            distorted_img = apply_distortion(sample.image, dist_name, dist_params)
            try:
                result = inference_fn(distorted_img)
                preds.append(result.get("fields", {}))
            except Exception as exc:
                logger.warning("Inference failed for distortion '%s': %s", dist_name, exc)
                preds.append({})
            gts.append(sample.ground_truth)

        metrics = evaluate_predictions(preds, gts, fields)
        results[dist_name] = {
            "overall_accuracy": metrics["overall_accuracy"],
            "exact_match": metrics["exact_match"],
            "macro_f1": metrics["macro_f1"],
        }

    return results


# ---------------------------------------------------------------------------
# Plotting Functions
# ---------------------------------------------------------------------------


def plot_training_curves(
    log_history: List[Dict[str, Any]],
    output_dir: Union[str, Path],
) -> None:
    """Plot training and validation loss curves from Trainer log history.

    Args:
        log_history: List of log dicts from ``trainer.state.log_history``.
        output_dir: Directory to save the plot.
    """
    _set_style()
    train_loss = [(e["epoch"], e["loss"]) for e in log_history if "loss" in e and "epoch" in e]
    eval_loss = [(e["epoch"], e["eval_loss"]) for e in log_history if "eval_loss" in e and "epoch" in e]
    eval_acc = [(e["epoch"], e.get("eval_field_accuracy", 0)) for e in log_history if "eval_field_accuracy" in e]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training Dynamics", fontsize=15, fontweight="bold", color=PALETTE["dark"])

    if train_loss:
        te, tl = zip(*train_loss)
        axes[0].plot(te, tl, color=PALETTE["primary"], label="Train Loss", marker="o", markersize=3)
    if eval_loss:
        ee, el = zip(*eval_loss)
        axes[0].plot(ee, el, color=PALETTE["secondary"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    if eval_acc:
        ae, aa = zip(*eval_acc)
        axes[1].plot(ae, aa, color=PALETTE["accent"], label="Val Field Accuracy", marker="D", markersize=4)
    axes[1].set_title("Validation Field Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()

    plt.tight_layout()
    out = ensure_dir(output_dir) / "training_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved training curves to %s", out)


def plot_field_accuracy(
    field_accuracy: Dict[str, float],
    output_dir: Union[str, Path],
    title: str = "Per-Field Extraction Accuracy",
) -> None:
    """Bar chart of per-field accuracy.

    Args:
        field_accuracy: Dict mapping field names to accuracy values.
        output_dir: Output directory.
        title: Plot title.
    """
    _set_style()
    fields = [f for f in EXTRACTION_FIELDS if f in field_accuracy]
    values = [field_accuracy[f] for f in fields]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(
        fields, values,
        color=FIELD_COLORS[:len(fields)],
        edgecolor="white", linewidth=0.5,
    )
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    overall = field_accuracy.get("overall", 0.0)
    ax.axhline(overall, color=PALETTE["dark"], linestyle="--", linewidth=1.5, label=f"Overall: {overall:.3f}")
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.1)
    ax.set_xticklabels(fields, rotation=30, ha="right")
    ax.legend()

    plt.tight_layout()
    out = ensure_dir(output_dir) / "field_accuracy.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved field accuracy plot to %s", out)


def plot_robustness_curves(
    robustness_results: Dict[str, Dict[str, float]],
    output_dir: Union[str, Path],
) -> None:
    """Line chart of accuracy across distortion types.

    Args:
        robustness_results: Output of :func:`evaluate_robustness`.
        output_dir: Output directory.
    """
    _set_style()
    distortions = list(robustness_results.keys())
    acc_values = [robustness_results[d]["overall_accuracy"] for d in distortions]
    f1_values = [robustness_results[d]["macro_f1"] for d in distortions]

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(distortions))
    ax.plot(x, acc_values, color=PALETTE["primary"], marker="o", label="Overall Accuracy", linewidth=2)
    ax.plot(x, f1_values, color=PALETTE["secondary"], marker="s", label="Macro F1", linewidth=2)
    ax.fill_between(x, acc_values, alpha=0.1, color=PALETTE["primary"])
    ax.fill_between(x, f1_values, alpha=0.1, color=PALETTE["secondary"])

    ax.set_xticks(x)
    ax.set_xticklabels(distortions, rotation=35, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Robustness Across Image Distortions", fontweight="bold")
    ax.legend()

    plt.tight_layout()
    out = ensure_dir(output_dir) / "robustness_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved robustness curves to %s", out)


def plot_lora_rank_comparison(
    experiment_results: Dict[str, Dict[str, float]],
    output_dir: Union[str, Path],
) -> None:
    """Grouped bar chart comparing LoRA rank ablation results.

    Args:
        experiment_results: Dict mapping experiment name → metrics dict.
        output_dir: Output directory.
    """
    _set_style()
    exps = list(experiment_results.keys())
    metrics = ["overall_accuracy", "exact_match", "macro_f1"]
    metric_labels = ["Overall Accuracy", "Exact Match", "Macro F1"]

    x = np.arange(len(exps))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        vals = [experiment_results[e].get(metric, 0.0) for e in exps]
        bars = ax.bar(x + i * width, vals, width, label=label,
                      color=list(PALETTE.values())[i], alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(exps, rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1)
    ax.set_title("LoRA Rank Ablation Study — Performance Comparison", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    out = ensure_dir(output_dir) / "lora_rank_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved LoRA rank comparison to %s", out)


def plot_inference_comparison(
    benchmark_results: Dict[str, Dict[str, float]],
    output_dir: Union[str, Path],
) -> None:
    """Bar charts comparing inference latency and memory across models.

    Args:
        benchmark_results: Dict mapping model name → {latency_ms, memory_mb, accuracy}.
        output_dir: Output directory.
    """
    _set_style()
    models = list(benchmark_results.keys())
    latencies = [benchmark_results[m].get("latency_ms", 0) for m in models]
    memories = [benchmark_results[m].get("memory_mb", 0) for m in models]
    accuracies = [benchmark_results[m].get("overall_accuracy", 0) for m in models]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Benchmark Comparison", fontsize=14, fontweight="bold")

    for ax, vals, title, unit, color in zip(
        axes,
        [latencies, memories, accuracies],
        ["Inference Latency", "GPU Memory Usage", "Overall Accuracy"],
        ["ms", "MB", ""],
        [PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"]],
    ):
        bars = ax.bar(models, vals, color=color, alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                    f"{val:.1f}{unit}", ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(f"Value ({unit})" if unit else "Value")
        ax.set_xticklabels(models, rotation=20, ha="right")

    plt.tight_layout()
    out = ensure_dir(output_dir) / "inference_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved inference comparison plot to %s", out)


# ---------------------------------------------------------------------------
# Main Evaluation Runner
# ---------------------------------------------------------------------------


def run_evaluation(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    output_dir: Union[str, Path] = "results",
    log_history: Optional[List[Dict[str, Any]]] = None,
    robustness_results: Optional[Dict[str, Dict[str, float]]] = None,
    experiment_name: str = "evaluation",
) -> Dict[str, Any]:
    """Run full evaluation, generate all plots, and save results.

    Args:
        predictions: Extracted field dicts from model.
        ground_truths: Ground-truth field dicts.
        output_dir: Root output directory.
        log_history: Optional Trainer log history for loss curves.
        robustness_results: Optional robustness evaluation output.
        experiment_name: Name tag used in saved filenames.

    Returns:
        Metrics dictionary.
    """
    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"

    metrics = evaluate_predictions(predictions, ground_truths)
    save_json(metrics, output_dir / f"{experiment_name}_metrics.json")
    logger.info("Metrics saved to %s", output_dir / f"{experiment_name}_metrics.json")

    # Plots
    plot_field_accuracy(metrics["field_accuracy"], plots_dir, title=f"Field Accuracy — {experiment_name}")

    if log_history:
        plot_training_curves(log_history, plots_dir)

    if robustness_results:
        plot_robustness_curves(robustness_results, plots_dir)

    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DocVision-AI Evaluation")
    parser.add_argument("--predictions", required=True, help="Path to predictions JSON file.")
    parser.add_argument("--ground-truths", required=True, help="Path to ground truths JSON file.")
    parser.add_argument("--output-dir", default="results", help="Output directory.")
    parser.add_argument("--experiment-name", default="evaluation")
    args = parser.parse_args()

    preds = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    gts = json.loads(Path(args.ground_truths).read_text(encoding="utf-8"))

    metrics = run_evaluation(preds, gts, args.output_dir, experiment_name=args.experiment_name)
    print(json.dumps(metrics, indent=2))
