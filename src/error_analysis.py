"""
DocVision-AI: Error Analysis Module
======================================
Systematically identifies, categorises, and documents model failures
to surface actionable insights for model improvement.

For each failure case, this module saves:
  - Original image (as PNG)
  - Ground truth JSON
  - Model prediction JSON
  - Per-field confidence scores
  - Failure category and sub-category
  - Root cause hypothesis
  - Suggested improvement strategy

At least 5 representative failure cases per category are collected.
A comprehensive HTML report is also generated for easy visual review.
"""

from __future__ import annotations

import html
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

matplotlib.use("Agg")

from src.utils import (
    EXTRACTION_FIELDS,
    ensure_dir,
    get_logger,
    normalize_field_value,
    save_json,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Failure Taxonomy
# ---------------------------------------------------------------------------

FAILURE_CATEGORIES = {
    "MISSING_FIELD": "Model predicted null for a field that exists in the document.",
    "WRONG_VALUE": "Model extracted the field but with an incorrect value.",
    "HALLUCINATION": "Model predicted a field value that does not appear in the document.",
    "FORMAT_ERROR": "Model extracted the correct text but in the wrong format.",
    "PARTIAL_MATCH": "Prediction partially matches ground truth (e.g., truncated amount).",
    "PARSE_FAILURE": "Model output could not be parsed as valid JSON.",
    "AMBIGUOUS_LAYOUT": "Document layout caused confusion between adjacent fields.",
    "LOW_IMAGE_QUALITY": "Image quality (blur, noise, rotation) caused extraction failure.",
}

IMPROVEMENT_STRATEGIES = {
    "MISSING_FIELD": [
        "Add more training examples with this field explicitly present.",
        "Augment prompt to explicitly list fields to extract.",
        "Increase LoRA rank to capture more document structure.",
    ],
    "WRONG_VALUE": [
        "Improve OCR quality with higher-resolution preprocessing.",
        "Add data augmentation for similar error patterns.",
        "Fine-tune on domain-specific examples of this field type.",
    ],
    "HALLUCINATION": [
        "Add negative examples where fields are absent.",
        "Use a lower temperature during generation.",
        "Enforce JSON schema validation post-inference.",
    ],
    "FORMAT_ERROR": [
        "Add date/amount normalisation in the prompt instruction.",
        "Post-process predictions with regex normalisation.",
        "Include format examples in the system prompt.",
    ],
    "PARTIAL_MATCH": [
        "Increase max_new_tokens to prevent truncation.",
        "Normalise amounts in ground truth before evaluation.",
    ],
    "PARSE_FAILURE": [
        "Apply more aggressive JSON repair in the parsing pipeline.",
        "Fine-tune with stricter JSON-only output supervision.",
    ],
    "AMBIGUOUS_LAYOUT": [
        "Use spatial position embeddings or layout-aware models.",
        "Pre-process image with layout detection before extraction.",
    ],
    "LOW_IMAGE_QUALITY": [
        "Add aggressive augmentation (blur, noise) to training data.",
        "Implement super-resolution preprocessing for low-quality inputs.",
        "Apply adaptive histogram equalisation before inference.",
    ],
}


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class FailureCase:
    """Represents a single documented failure case.

    Attributes:
        sample_id: Unique identifier for the sample.
        image: Original PIL image.
        ground_truth: Ground-truth extraction dictionary.
        prediction: Model predicted extraction dictionary.
        confidence: Per-field confidence scores.
        failed_fields: List of field names that failed.
        failure_category: Primary failure category from FAILURE_CATEGORIES.
        failure_reason: Detailed description of the failure.
        suggested_improvements: List of actionable improvement strategies.
        metadata: Additional context (distortion applied, source, etc.).
    """

    sample_id: str
    image: Image.Image
    ground_truth: Dict[str, Optional[str]]
    prediction: Dict[str, Optional[str]]
    confidence: Dict[str, float]
    failed_fields: List[str]
    failure_category: str
    failure_reason: str
    suggested_improvements: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Failure Categorisation Logic
# ---------------------------------------------------------------------------


def categorise_failure(
    field: str,
    gt_value: Optional[str],
    pred_value: Optional[str],
    confidence: float,
    raw_output: str = "",
) -> Tuple[str, str]:
    """Determine the failure category and reason for a single field mismatch.

    Args:
        field: Field name.
        gt_value: Ground-truth value.
        pred_value: Predicted value.
        confidence: Confidence score for this prediction.
        raw_output: Raw model output text.

    Returns:
        Tuple of (failure_category, failure_reason).
    """
    gt_norm = normalize_field_value(gt_value)
    pred_norm = normalize_field_value(pred_value)

    if not pred_norm and gt_norm:
        return (
            "MISSING_FIELD",
            f"Field '{field}' has ground truth '{gt_norm}' but model predicted null. "
            f"Confidence={confidence:.2f}.",
        )

    if pred_norm and not gt_norm:
        return (
            "HALLUCINATION",
            f"Field '{field}' is absent in ground truth but model predicted '{pred_norm}'. "
            f"Confidence={confidence:.2f}. Possible hallucination.",
        )

    # Check for partial match
    if gt_norm and pred_norm and (gt_norm in pred_norm or pred_norm in gt_norm):
        return (
            "PARTIAL_MATCH",
            f"Partial match: ground truth='{gt_norm}', prediction='{pred_norm}'. "
            "Possible truncation or prefix/suffix issue.",
        )

    # Check for format issue (same digits, different format)
    gt_digits = "".join(c for c in gt_norm if c.isdigit())
    pred_digits = "".join(c for c in pred_norm if c.isdigit())
    if gt_digits and pred_digits and gt_digits == pred_digits:
        return (
            "FORMAT_ERROR",
            f"Numeric digits match but format differs: ground truth='{gt_norm}', "
            f"prediction='{pred_norm}'. Check date/currency format normalisation.",
        )

    if not raw_output.strip().startswith("{") and "json" not in raw_output.lower()[:50]:
        return (
            "PARSE_FAILURE",
            f"Model output may not be valid JSON. Raw output starts with: '{raw_output[:100]}'.",
        )

    return (
        "WRONG_VALUE",
        f"Field '{field}': expected '{gt_norm}', got '{pred_norm}'. "
        f"Confidence={confidence:.2f}.",
    )


# ---------------------------------------------------------------------------
# Analysis Pipeline
# ---------------------------------------------------------------------------


def analyse_failures(
    samples: List[Any],
    inference_fn: Any,
    output_dir: Union[str, Path],
    max_cases_per_category: int = 5,
) -> List[FailureCase]:
    """Run the full failure analysis pipeline on a sample set.

    Args:
        samples: List of :class:`DocumentSample` objects.
        inference_fn: Callable accepting PIL image, returning extraction dict.
        output_dir: Directory to save failure analysis artifacts.
        max_cases_per_category: Max failure cases to collect per category.

    Returns:
        List of :class:`FailureCase` objects.
    """
    output_dir = Path(output_dir)
    images_dir = ensure_dir(output_dir / "failure_images")

    failure_cases: List[FailureCase] = []
    category_counts: Dict[str, int] = {cat: 0 for cat in FAILURE_CATEGORIES}
    total_processed = 0

    logger.info("Starting failure analysis on %d samples...", len(samples))

    for i, sample in enumerate(samples):
        try:
            result = inference_fn(sample.image)
        except Exception as exc:
            logger.warning("Inference error on sample %d: %s", i, exc)
            continue

        fields = result.get("fields", {})
        confidence = result.get("confidence", {})
        raw_output = result.get("raw_output", "")
        total_processed += 1

        # Identify failed fields
        failed_fields = [
            f for f in EXTRACTION_FIELDS
            if normalize_field_value(sample.ground_truth.get(f)) != normalize_field_value(fields.get(f))
        ]

        if not failed_fields:
            continue  # Correct prediction — skip

        # Categorise primary failure
        primary_category = "WRONG_VALUE"
        primary_reason = ""
        for fld in failed_fields:
            cat, reason = categorise_failure(
                fld,
                sample.ground_truth.get(fld),
                fields.get(fld),
                confidence.get(fld, 0.0),
                raw_output,
            )
            # Priority order: PARSE_FAILURE > MISSING_FIELD > HALLUCINATION > others
            priority = ["PARSE_FAILURE", "MISSING_FIELD", "HALLUCINATION", "AMBIGUOUS_LAYOUT",
                        "LOW_IMAGE_QUALITY", "FORMAT_ERROR", "PARTIAL_MATCH", "WRONG_VALUE"]
            if priority.index(cat) < priority.index(primary_category):
                primary_category = cat
                primary_reason = reason

        if category_counts[primary_category] >= max_cases_per_category:
            continue

        category_counts[primary_category] += 1
        sample_id = sample.metadata.get("sample_id", f"sample_{i:04d}")
        improvements = IMPROVEMENT_STRATEGIES.get(primary_category, [])[:3]

        fc = FailureCase(
            sample_id=sample_id,
            image=sample.image,
            ground_truth=sample.ground_truth,
            prediction=fields,
            confidence=confidence,
            failed_fields=failed_fields,
            failure_category=primary_category,
            failure_reason=primary_reason,
            suggested_improvements=improvements,
            metadata=sample.metadata,
        )
        failure_cases.append(fc)

        # Save image
        img_path = images_dir / f"{sample_id}_{primary_category}.png"
        sample.image.save(img_path)

    logger.info(
        "Failure analysis complete. Total processed: %d | Failures captured: %d",
        total_processed, len(failure_cases),
    )
    for cat, count in category_counts.items():
        if count > 0:
            logger.info("  %-25s: %d cases", cat, count)

    return failure_cases


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------


def visualise_failure_case(
    failure: FailureCase,
    output_path: Union[str, Path],
) -> None:
    """Generate a side-by-side comparison figure for a failure case.

    Args:
        failure: :class:`FailureCase` to visualise.
        output_path: Path to save the figure PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle(
        f"Failure Case: {failure.sample_id} | Category: {failure.failure_category}",
        fontsize=13, fontweight="bold", color="#2C3E50"
    )

    # Document image
    axes[0].imshow(failure.image)
    axes[0].set_title("Document Image", fontsize=11)
    axes[0].axis("off")

    # Ground truth vs prediction table
    axes[1].axis("off")
    table_data = []
    for f in EXTRACTION_FIELDS:
        gt_val = str(failure.ground_truth.get(f) or "N/A")[:30]
        pred_val = str(failure.prediction.get(f) or "N/A")[:30]
        conf = failure.confidence.get(f, 0.0)
        match = "✓" if f not in failure.failed_fields else "✗"
        table_data.append([f, gt_val, pred_val, f"{conf:.2f}", match])

    table = axes[1].table(
        cellText=table_data,
        colLabels=["Field", "Ground Truth", "Prediction", "Confidence", "Match"],
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(True)
    table.scale(1, 1.6)

    # Colour mismatch rows
    for row_idx, row in enumerate(table_data):
        if row[4] == "✗":
            for col_idx in range(5):
                table[(row_idx + 1, col_idx)].set_facecolor("#FFE0E0")

    # Annotations
    y_text = -0.05
    axes[1].text(0, y_text, f"Reason: {failure.failure_reason[:120]}",
                 transform=axes[1].transAxes, fontsize=8, color="#7F8C8D",
                 wrap=True, va="top")

    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------


def generate_html_report(
    failure_cases: List[FailureCase],
    output_dir: Union[str, Path],
    report_filename: str = "failure_analysis_report.html",
) -> Path:
    """Generate a standalone HTML report of all failure cases.

    Args:
        failure_cases: List of :class:`FailureCase` objects.
        output_dir: Directory to write the report.
        report_filename: Name for the HTML file.

    Returns:
        Path to the generated HTML file.
    """
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    rows = []
    for fc in failure_cases:
        gt_json = html.escape(json.dumps(fc.ground_truth, indent=2))
        pred_json = html.escape(json.dumps(fc.prediction, indent=2))
        improvements = "".join(f"<li>{html.escape(s)}</li>" for s in fc.suggested_improvements)

        img_path = output_dir / "failure_images" / f"{fc.sample_id}_{fc.failure_category}.png"
        img_tag = f'<img src="failure_images/{fc.sample_id}_{fc.failure_category}.png" style="max-width:300px;">' \
                  if img_path.exists() else "<em>Image not available</em>"

        rows.append(f"""
        <div class="case">
          <h3>#{fc.sample_id} — <span class="cat">{fc.failure_category}</span></h3>
          <div class="columns">
            <div>{img_tag}</div>
            <div>
              <h4>Ground Truth</h4><pre>{gt_json}</pre>
              <h4>Prediction</h4><pre>{pred_json}</pre>
            </div>
            <div>
              <h4>Analysis</h4>
              <p><strong>Failed fields:</strong> {", ".join(fc.failed_fields)}</p>
              <p><strong>Reason:</strong> {html.escape(fc.failure_reason)}</p>
              <p><strong>Category:</strong> {html.escape(FAILURE_CATEGORIES.get(fc.failure_category, ""))}</p>
              <h4>Suggested Improvements</h4><ul>{improvements}</ul>
            </div>
          </div>
        </div>
        """)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>DocVision-AI — Failure Analysis Report</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; background: #F4F6F9; color: #2C3E50; margin: 0; padding: 20px; }}
  h1 {{ color: #1A252F; border-bottom: 3px solid #4F8EF7; padding-bottom: 10px; }}
  .case {{ background: white; border-radius: 8px; padding: 20px; margin: 20px 0; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  .cat {{ color: #E74C3C; font-weight: bold; }}
  .columns {{ display: grid; grid-template-columns: 1fr 2fr 2fr; gap: 20px; margin-top: 15px; }}
  pre {{ background: #F8F9FA; border-radius: 4px; padding: 10px; font-size: 11px; overflow-x: auto; }}
  img {{ border: 1px solid #ddd; border-radius: 4px; }}
  h4 {{ color: #4F8EF7; margin: 8px 0 4px; }}
  p {{ margin: 4px 0; font-size: 13px; }}
  ul {{ font-size: 12px; padding-left: 18px; }}
  .summary {{ background: #EBF5FB; border-radius: 8px; padding: 15px; margin-bottom: 20px; }}
</style>
</head>
<body>
<h1>DocVision-AI — Failure Analysis Report</h1>
<div class="summary">
  <strong>Total Failure Cases:</strong> {len(failure_cases)}<br>
  <strong>Categories Covered:</strong> {len(set(fc.failure_category for fc in failure_cases))}
</div>
{"".join(rows)}
</body>
</html>"""

    report_path = output_dir / report_filename
    report_path.write_text(html_content, encoding="utf-8")
    logger.info("HTML failure analysis report saved to: %s", report_path)
    return report_path


# ---------------------------------------------------------------------------
# Full Pipeline
# ---------------------------------------------------------------------------


def run_error_analysis(
    samples: List[Any],
    inference_fn: Any,
    output_dir: Union[str, Path] = "results/error_analysis",
    max_cases_per_category: int = 5,
) -> Dict[str, Any]:
    """Run the complete error analysis pipeline and save all artifacts.

    Args:
        samples: Test samples to analyse.
        inference_fn: Model inference callable.
        output_dir: Root output directory.
        max_cases_per_category: Max failures per category.

    Returns:
        Summary dictionary with category counts and report path.
    """
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    failure_cases = analyse_failures(samples, inference_fn, output_dir, max_cases_per_category)

    # Save structured failure data
    failure_dicts = []
    for fc in failure_cases:
        viz_path = output_dir / f"viz_{fc.sample_id}.png"
        visualise_failure_case(fc, viz_path)
        failure_dicts.append({
            "sample_id": fc.sample_id,
            "failed_fields": fc.failed_fields,
            "failure_category": fc.failure_category,
            "failure_reason": fc.failure_reason,
            "suggested_improvements": fc.suggested_improvements,
            "ground_truth": fc.ground_truth,
            "prediction": fc.prediction,
            "confidence": fc.confidence,
            "metadata": fc.metadata,
        })

    save_json(failure_dicts, output_dir / "failure_cases.json")
    report_path = generate_html_report(failure_cases, output_dir)

    category_summary = {}
    for fc in failure_cases:
        category_summary[fc.failure_category] = category_summary.get(fc.failure_category, 0) + 1

    return {
        "total_failures_analysed": len(failure_cases),
        "category_distribution": category_summary,
        "report_path": str(report_path),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DocVision-AI Error Analysis")
    parser.add_argument("--model-config", default="configs/model_config.yaml")
    parser.add_argument("--checkpoint", default=None, help="LoRA checkpoint path.")
    parser.add_argument("--data-config", default="configs/data_config.yaml")
    parser.add_argument("--output-dir", default="results/error_analysis")
    parser.add_argument("--max-cases", type=int, default=5)
    args = parser.parse_args()

    from src.dataset import build_dataset
    from src.inference import build_inference_engine
    from src.utils import build_extraction_prompt, load_yaml_config

    model_cfg = load_yaml_config(args.model_config)
    data_cfg = load_yaml_config(args.data_config)

    engine = build_inference_engine(args.model_config, lora_checkpoint=args.checkpoint)

    _, _, test_ds = build_dataset(
        data_cfg.get("dataset", data_cfg),
        engine.processor,
        build_extraction_prompt(),
    )

    def _infer(image: Any) -> Dict[str, Any]:
        return engine.extract(image)

    test_samples = [test_ds.samples[i] for i in range(min(100, len(test_ds.samples)))]
    summary = run_error_analysis(test_samples, _infer, args.output_dir, args.max_cases)
    print(json.dumps(summary, indent=2))
