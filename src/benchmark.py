"""
DocVision-AI: Benchmarking Module
====================================
Compares the fine-tuned DocVision model against:
  1. The base model (zero-shot)
  2. EasyOCR / Tesseract as traditional OCR baselines

Measures and reports:
  - Field extraction accuracy (per-field and overall)
  - Exact-match accuracy
  - Macro F1
  - Inference latency (mean ± std over N runs)
  - GPU memory consumption
  - Model parameter count and size
  - OCR pipeline comparison (EasyOCR or Tesseract)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from src.evaluate import (
    evaluate_predictions,
    plot_inference_comparison,
    plot_lora_rank_comparison,
)
from src.utils import (
    EXTRACTION_FIELDS,
    Timer,
    compute_field_accuracy,
    ensure_dir,
    get_gpu_memory_reserved_mb,
    get_logger,
    get_model_size_mb,
    normalize_field_value,
    parse_json_output,
    save_json,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# OCR Baseline
# ---------------------------------------------------------------------------


def _run_easyocr(image: Any) -> str:
    """Run EasyOCR on an image and return concatenated detected text.

    Args:
        image: PIL image or numpy array.

    Returns:
        Detected text as a newline-joined string.
    """
    try:
        import easyocr  # type: ignore
        import numpy as np

        reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
        img_arr = np.array(image)
        results = reader.readtext(img_arr, detail=0)
        return "\n".join(results)
    except ImportError:
        return _run_tesseract(image)


def _run_tesseract(image: Any) -> str:
    """Run Tesseract OCR on an image and return extracted text.

    Args:
        image: PIL image.

    Returns:
        Detected text string.
    """
    try:
        import pytesseract  # type: ignore

        return pytesseract.image_to_string(image)
    except (ImportError, Exception) as exc:
        logger.warning("Tesseract not available: %s. Returning empty OCR text.", exc)
        return ""


def extract_fields_from_ocr_text(
    ocr_text: str,
    ground_truth: Dict[str, Any],
) -> Dict[str, Optional[str]]:
    """Heuristically extract fields from raw OCR text using pattern matching.

    This function applies rule-based regex patterns to map OCR output
    to structured fields, serving as the OCR baseline extraction method.

    Args:
        ocr_text: Raw OCR text from EasyOCR or Tesseract.
        ground_truth: Ground-truth dict used to determine expected currencies.

    Returns:
        Extracted field dictionary.
    """
    import re

    lines = [l.strip() for l in ocr_text.split("\n") if l.strip()]
    result: Dict[str, Optional[str]] = {f: None for f in EXTRACTION_FIELDS}

    # Merchant: first non-empty line often contains merchant name
    if lines:
        result["merchant_name"] = lines[0]

    # Date patterns
    date_pattern = re.compile(
        r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{2}[/-]\d{2}|\d{1,2}\s+\w+\s+\d{4})\b"
    )
    date_match = date_pattern.search(ocr_text)
    if date_match:
        result["date"] = date_match.group(0)

    # Invoice number
    inv_pattern = re.compile(r"(?:invoice|inv|receipt|rcp|bill|order)\s*[#:\-]?\s*([A-Z0-9\-]+)", re.IGNORECASE)
    inv_match = inv_pattern.search(ocr_text)
    if inv_match:
        result["invoice_number"] = inv_match.group(1)

    # Total amount
    total_pattern = re.compile(
        r"(?:total|amount due|grand total|balance due)[:\s]*[$£€₹]?\s*(\d[\d,]*\.?\d*)", re.IGNORECASE
    )
    total_match = total_pattern.search(ocr_text)
    if total_match:
        result["total_amount"] = total_match.group(1).replace(",", "")

    # Tax amount
    tax_pattern = re.compile(
        r"(?:tax|vat|gst|hst)[:\s]*[$£€₹]?\s*(\d[\d,]*\.?\d*)", re.IGNORECASE
    )
    tax_match = tax_pattern.search(ocr_text)
    if tax_match:
        result["tax_amount"] = tax_match.group(1).replace(",", "")

    # Currency
    currency_pattern = re.compile(r"\b(USD|EUR|GBP|INR|AUD|CAD|SGD|JPY|AED|CHF)\b", re.IGNORECASE)
    currency_match = currency_pattern.search(ocr_text)
    if currency_match:
        result["currency"] = currency_match.group(0).upper()

    return result


def benchmark_ocr_baseline(
    test_samples: List[Any],
    use_easyocr: bool = True,
) -> Dict[str, Any]:
    """Run the OCR baseline benchmark on test samples.

    Args:
        test_samples: List of :class:`DocumentSample` objects.
        use_easyocr: If True, try EasyOCR; if False, use Tesseract.

    Returns:
        Benchmark results dictionary including metrics and timing.
    """
    logger.info("Running OCR baseline benchmark (easyocr=%s)...", use_easyocr)
    predictions: List[Dict[str, Any]] = []
    ground_truths: List[Dict[str, Any]] = []
    latencies: List[float] = []

    ocr_fn = _run_easyocr if use_easyocr else _run_tesseract

    for i, sample in enumerate(test_samples):
        if i % 20 == 0:
            logger.info("OCR baseline: %d/%d", i, len(test_samples))
        with Timer() as t:
            ocr_text = ocr_fn(sample.image)
            extracted = extract_fields_from_ocr_text(ocr_text, sample.ground_truth)
        latencies.append(t.elapsed * 1000)
        predictions.append(extracted)
        ground_truths.append(sample.ground_truth)

    metrics = evaluate_predictions(predictions, ground_truths)
    metrics["latency_ms"] = round(float(np.mean(latencies)), 2)
    metrics["latency_std_ms"] = round(float(np.std(latencies)), 2)
    metrics["memory_mb"] = 0.0
    metrics["model_size_mb"] = 0.0
    metrics["source"] = "easyocr" if use_easyocr else "tesseract"
    return metrics


# ---------------------------------------------------------------------------
# VLM Benchmark
# ---------------------------------------------------------------------------


def benchmark_vlm(
    inference_fn: Callable[[Any], Dict[str, Any]],
    test_samples: List[Any],
    model_name: str,
    model: Optional[Any] = None,
) -> Dict[str, Any]:
    """Benchmark a VLM inference function on test samples.

    Args:
        inference_fn: Callable accepting a PIL image, returning extraction dict.
        test_samples: List of :class:`DocumentSample` objects.
        model_name: Human-readable model name for logging.
        model: Optional model object for size reporting.

    Returns:
        Benchmark results dictionary.
    """
    logger.info("Benchmarking VLM: %s on %d samples...", model_name, len(test_samples))
    predictions: List[Dict[str, Any]] = []
    ground_truths: List[Dict[str, Any]] = []
    latencies: List[float] = []
    peak_memories: List[float] = []

    for i, sample in enumerate(test_samples):
        if i % 10 == 0:
            logger.info("VLM benchmark '%s': %d/%d", model_name, i, len(test_samples))
        try:
            result = inference_fn(sample.image)
            fields = result.get("fields", {})
            latencies.append(result.get("latency_ms", 0.0))
            peak_memories.append(result.get("gpu_memory_mb", 0.0))
        except Exception as exc:
            logger.warning("Inference failed for sample %d: %s", i, exc)
            fields = {}
            latencies.append(0.0)
            peak_memories.append(0.0)

        predictions.append(fields)
        ground_truths.append(sample.ground_truth)

    metrics = evaluate_predictions(predictions, ground_truths)
    metrics["latency_ms"] = round(float(np.mean(latencies)), 2)
    metrics["latency_std_ms"] = round(float(np.std(latencies)), 2)
    metrics["memory_mb"] = round(float(np.mean(peak_memories)), 2)
    metrics["model_size_mb"] = round(get_model_size_mb(model), 2) if model else 0.0
    metrics["source"] = model_name
    return metrics


# ---------------------------------------------------------------------------
# Experiment Aggregation
# ---------------------------------------------------------------------------


def aggregate_experiment_results(
    results_dir: Union[str, Path],
    experiment_ids: List[str],
) -> Dict[str, Dict[str, float]]:
    """Load and aggregate results from multiple saved experiment metric JSONs.

    Args:
        results_dir: Root results directory.
        experiment_ids: List of experiment subdirectory names.

    Returns:
        Dict mapping experiment ID → flattened metrics dict.
    """
    results_dir = Path(results_dir)
    aggregated: Dict[str, Dict[str, float]] = {}

    for exp_id in experiment_ids:
        metrics_path = results_dir / exp_id / f"{exp_id}_metrics.json"
        if metrics_path.exists():
            with metrics_path.open("r") as fh:
                m = json.load(fh)
            aggregated[exp_id] = {
                "overall_accuracy": m.get("overall_accuracy", 0.0),
                "exact_match": m.get("exact_match", 0.0),
                "macro_f1": m.get("macro_f1", 0.0),
                "precision": m.get("precision", 0.0),
                "recall": m.get("recall", 0.0),
                "latency_ms": m.get("latency_ms", 0.0),
                "memory_mb": m.get("memory_mb", 0.0),
            }
        else:
            logger.warning("Metrics file not found for experiment: %s", exp_id)

    return aggregated


# ---------------------------------------------------------------------------
# Full Benchmark Runner
# ---------------------------------------------------------------------------


def run_full_benchmark(
    base_inference_fn: Callable,
    finetuned_inference_fn: Callable,
    test_samples: List[Any],
    output_dir: Union[str, Path] = "results",
    base_model: Optional[Any] = None,
    finetuned_model: Optional[Any] = None,
    run_ocr_baseline: bool = True,
) -> Dict[str, Any]:
    """Run the complete benchmark suite and generate all comparison plots.

    Args:
        base_inference_fn: Zero-shot inference function.
        finetuned_inference_fn: Fine-tuned model inference function.
        test_samples: Test set samples.
        output_dir: Results output directory.
        base_model: Base model for size computation.
        finetuned_model: Fine-tuned model for size computation.
        run_ocr_baseline: Whether to run the OCR baseline comparison.

    Returns:
        Dictionary of all benchmark results keyed by model name.
    """
    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    ensure_dir(plots_dir)

    benchmark_results: Dict[str, Any] = {}

    # Base model
    benchmark_results["Base (Zero-Shot)"] = benchmark_vlm(
        base_inference_fn, test_samples, "Base (Zero-Shot)", base_model
    )

    # Fine-tuned model
    benchmark_results["Fine-Tuned (LoRA)"] = benchmark_vlm(
        finetuned_inference_fn, test_samples, "Fine-Tuned (LoRA)", finetuned_model
    )

    # OCR baseline
    if run_ocr_baseline:
        benchmark_results["EasyOCR Baseline"] = benchmark_ocr_baseline(test_samples, use_easyocr=True)

    # Save raw results
    save_json(benchmark_results, output_dir / "benchmark_results.json")
    logger.info("Benchmark results saved.")

    # Generate plots
    plot_inference_comparison(benchmark_results, plots_dir)

    # Tabulate summary
    logger.info("\n%s", "=" * 70)
    logger.info("%-30s %-12s %-12s %-12s %-12s", "Model", "Accuracy", "Exact Match", "Macro F1", "Latency(ms)")
    logger.info("-" * 70)
    for model_name, m in benchmark_results.items():
        logger.info(
            "%-30s %-12.4f %-12.4f %-12.4f %-12.1f",
            model_name,
            m.get("overall_accuracy", 0),
            m.get("exact_match", 0),
            m.get("macro_f1", 0),
            m.get("latency_ms", 0),
        )
    logger.info("=" * 70)

    return benchmark_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DocVision-AI Benchmarking Suite")
    parser.add_argument("--results-dir", default="results", help="Directory with experiment metric JSONs.")
    parser.add_argument(
        "--experiments", nargs="+",
        default=["exp1_base", "exp2_lora_r4", "exp3_lora_r8", "exp4_lora_r16"],
        help="Experiment IDs to compare.",
    )
    parser.add_argument("--output-dir", default="results", help="Output directory for plots.")
    args = parser.parse_args()

    agg = aggregate_experiment_results(args.results_dir, args.experiments)
    if agg:
        plot_lora_rank_comparison(agg, Path(args.output_dir) / "plots")
        print(json.dumps(agg, indent=2))
    else:
        logger.warning("No experiment results found. Run training and evaluation first.")
