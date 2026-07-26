"""
DocVision-AI: Core Utilities Module
====================================
Provides shared infrastructure for logging, configuration loading,
metric computation, image manipulation, and reproducibility.

All utilities follow SOLID principles and are designed for reuse
across training, evaluation, inference, and analysis pipelines.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import yaml
from PIL import Image

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted logger.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.
        level: Logging level (default: INFO).

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Configuration Loading
# ---------------------------------------------------------------------------


def load_yaml_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML configuration file and return it as a nested dict.

    Args:
        config_path: Path to the ``.yaml`` or ``.yml`` file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file cannot be parsed.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    logger.debug("Loaded config from %s", config_path)
    return config


def merge_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge multiple config dicts. Later dicts override earlier ones.

    Args:
        *configs: Variable number of configuration dictionaries.

    Returns:
        Merged configuration dictionary.
    """
    result: Dict[str, Any] = {}
    for cfg in configs:
        for key, value in cfg.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = merge_configs(result[key], value)
            else:
                result[key] = value
    return result


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across all relevant libraries for reproducibility.

    Args:
        seed: Integer random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info("Random seed set to %d", seed)


# ---------------------------------------------------------------------------
# Device & Memory Utilities
# ---------------------------------------------------------------------------


def get_device() -> torch.device:
    """Return the optimal available computation device.

    Returns:
        ``torch.device`` for CUDA, MPS (Apple Silicon), or CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_gpu_memory_mb() -> float:
    """Return currently allocated GPU memory in megabytes.

    Returns:
        Allocated GPU memory in MB, or 0.0 if CUDA is unavailable.
    """
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 ** 2)
    return 0.0


def get_gpu_memory_reserved_mb() -> float:
    """Return GPU memory reserved by the PyTorch allocator in megabytes.

    Returns:
        Reserved GPU memory in MB, or 0.0 if CUDA is unavailable.
    """
    if torch.cuda.is_available():
        return torch.cuda.memory_reserved() / (1024 ** 2)
    return 0.0


def get_model_size_mb(model: torch.nn.Module) -> float:
    """Compute the total parameter size of a model in megabytes.

    Args:
        model: PyTorch model to measure.

    Returns:
        Parameter size in megabytes.
    """
    total_params = sum(p.numel() * p.element_size() for p in model.parameters())
    return total_params / (1024 ** 2)


def count_trainable_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """Count trainable and total parameters of a model.

    Args:
        model: PyTorch model.

    Returns:
        Tuple of (trainable_params, total_params).
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


# ---------------------------------------------------------------------------
# Image Utilities
# ---------------------------------------------------------------------------


def load_image(image_path: Union[str, Path]) -> Image.Image:
    """Load an image from disk and convert to RGB.

    Args:
        image_path: Path to the image file.

    Returns:
        PIL RGB image.

    Raises:
        FileNotFoundError: If the image file does not exist.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    return Image.open(image_path).convert("RGB")


def resize_image(
    image: Image.Image,
    max_size: int = 1024,
    keep_aspect: bool = True,
) -> Image.Image:
    """Resize an image to fit within ``max_size`` on the longest edge.

    Args:
        image: Input PIL image.
        max_size: Maximum dimension in pixels.
        keep_aspect: Preserve aspect ratio if True.

    Returns:
        Resized PIL image.
    """
    w, h = image.size
    if keep_aspect:
        scale = min(max_size / w, max_size / h)
        if scale < 1.0:
            new_w, new_h = int(w * scale), int(h * scale)
            image = image.resize((new_w, new_h), Image.LANCZOS)
    else:
        image = image.resize((max_size, max_size), Image.LANCZOS)
    return image


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to a NumPy uint8 array (H, W, C).

    Args:
        image: Input PIL image.

    Returns:
        NumPy array of shape (H, W, C).
    """
    return np.array(image)


def numpy_to_pil(array: np.ndarray) -> Image.Image:
    """Convert a NumPy uint8 array (H, W, C) to a PIL image.

    Args:
        array: NumPy array of shape (H, W, C) with dtype uint8.

    Returns:
        PIL RGB image.
    """
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array)


# ---------------------------------------------------------------------------
# JSON / Text Utilities
# ---------------------------------------------------------------------------


EXTRACTION_FIELDS = [
    "merchant_name",
    "date",
    "invoice_number",
    "total_amount",
    "tax_amount",
    "currency",
    "customer_name",
    "id_number",
]


def parse_json_output(text: str) -> Dict[str, Any]:
    """Robustly extract a JSON object from model-generated text.

    Handles cases where the model wraps JSON in markdown code fences,
    adds explanatory text, or produces slightly malformed JSON.

    Args:
        text: Raw model output string.

    Returns:
        Parsed dictionary, or an empty dict on total failure.
    """
    # Strip markdown code fences
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = text.replace("```", "").strip()

    # Find the first JSON object in the text
    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    if json_match:
        candidate = json_match.group(0)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            # Attempt to fix common issues: trailing commas
            candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    logger.warning("Failed to parse JSON from model output: %s", text[:200])
    return {}


def normalize_field_value(value: Any) -> str:
    """Normalise a field value for comparison: lower-case, stripped, no extra whitespace.

    Args:
        value: Raw field value (string, number, or None).

    Returns:
        Normalised string representation.
    """
    if value is None:
        return ""
    return " ".join(str(value).lower().strip().split())


def build_extraction_prompt(include_confidence: bool = True) -> str:
    """Return the instruction prompt used for structured field extraction.

    Args:
        include_confidence: If True, ask the model to include confidence scores.

    Returns:
        Prompt string.
    """
    fields = "\n".join(f"  - {f}" for f in EXTRACTION_FIELDS)
    confidence_instruction = (
        "\nFor each field, also provide a confidence score between 0.0 and 1.0 "
        "as <field>_confidence. Set to 0.0 if the field is absent."
        if include_confidence
        else ""
    )
    return (
        "You are a document information extraction system. "
        "Analyze the provided document image and extract the following fields "
        "in valid JSON format:\n"
        f"{fields}\n"
        "If a field is not present in the document, set its value to null."
        f"{confidence_instruction}\n"
        "Respond ONLY with the JSON object, no additional text."
    )


# ---------------------------------------------------------------------------
# Metrics Utilities
# ---------------------------------------------------------------------------


def compute_field_accuracy(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    fields: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Compute per-field and overall extraction accuracy.

    Accuracy for a field is the fraction of samples where the predicted
    value exactly matches the ground-truth after normalisation.

    Args:
        predictions: List of predicted extraction dictionaries.
        ground_truths: List of ground-truth extraction dictionaries.
        fields: Fields to evaluate; defaults to all EXTRACTION_FIELDS.

    Returns:
        Dictionary mapping each field name (and "overall") to its accuracy.
    """
    if fields is None:
        fields = EXTRACTION_FIELDS
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have equal length")

    field_correct: Dict[str, int] = {f: 0 for f in fields}
    field_total: Dict[str, int] = {f: 0 for f in fields}

    for pred, gt in zip(predictions, ground_truths):
        for field in fields:
            gt_val = normalize_field_value(gt.get(field))
            pred_val = normalize_field_value(pred.get(field))
            field_total[field] += 1
            if gt_val == pred_val:
                field_correct[field] += 1

    results: Dict[str, float] = {}
    total_correct = 0
    total_count = 0
    for field in fields:
        if field_total[field] > 0:
            acc = field_correct[field] / field_total[field]
            results[field] = round(acc, 4)
            total_correct += field_correct[field]
            total_count += field_total[field]
        else:
            results[field] = 0.0

    results["overall"] = round(total_correct / total_count, 4) if total_count > 0 else 0.0
    return results


def compute_exact_match(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    fields: Optional[List[str]] = None,
) -> float:
    """Compute exact-match accuracy: fraction of samples where ALL fields match.

    Args:
        predictions: List of predicted extraction dictionaries.
        ground_truths: List of ground-truth extraction dictionaries.
        fields: Fields to evaluate; defaults to all EXTRACTION_FIELDS.

    Returns:
        Exact-match accuracy as a float in [0, 1].
    """
    if fields is None:
        fields = EXTRACTION_FIELDS
    exact_matches = 0
    for pred, gt in zip(predictions, ground_truths):
        if all(
            normalize_field_value(pred.get(f)) == normalize_field_value(gt.get(f))
            for f in fields
        ):
            exact_matches += 1
    return round(exact_matches / len(predictions), 4) if predictions else 0.0


def compute_precision_recall_f1(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    fields: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Compute macro-averaged precision, recall, and F1 across all fields.

    Each field is treated as a binary classification: correct (1) or incorrect (0).

    Args:
        predictions: List of predicted extraction dictionaries.
        ground_truths: List of ground-truth extraction dictionaries.
        fields: Fields to evaluate.

    Returns:
        Dictionary with keys "precision", "recall", "f1".
    """
    if fields is None:
        fields = EXTRACTION_FIELDS

    precisions, recalls, f1s = [], [], []
    for field in fields:
        tp = fp = fn = 0
        for pred, gt in zip(predictions, ground_truths):
            gt_val = normalize_field_value(gt.get(field))
            pred_val = normalize_field_value(pred.get(field))
            if pred_val and gt_val:
                if pred_val == gt_val:
                    tp += 1
                else:
                    fp += 1
                    fn += 1
            elif pred_val and not gt_val:
                fp += 1
            elif not pred_val and gt_val:
                fn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    return {
        "precision": round(float(np.mean(precisions)), 4),
        "recall": round(float(np.mean(recalls)), 4),
        "f1": round(float(np.mean(f1s)), 4),
    }


# ---------------------------------------------------------------------------
# Timing Utilities
# ---------------------------------------------------------------------------


class Timer:
    """Context manager for measuring elapsed wall-clock time.

    Example::

        with Timer() as t:
            run_inference(image)
        print(f"Elapsed: {t.elapsed:.3f}s")
    """

    def __init__(self) -> None:
        self.elapsed: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.elapsed = time.perf_counter() - self._start


# ---------------------------------------------------------------------------
# File I/O Utilities
# ---------------------------------------------------------------------------


def save_json(data: Any, path: Union[str, Path], indent: int = 2) -> None:
    """Serialise ``data`` to a JSON file.

    Args:
        data: JSON-serialisable object.
        path: Destination file path.
        indent: JSON indentation level.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, ensure_ascii=False, default=str)
    logger.debug("Saved JSON to %s", path)


def load_json(path: Union[str, Path]) -> Any:
    """Load a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        Deserialised Python object.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create a directory (and parents) if it does not exist.

    Args:
        path: Target directory path.

    Returns:
        Resolved :class:`Path` object.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Confidence Score Extraction
# ---------------------------------------------------------------------------


def extract_confidence_scores(
    parsed_output: Dict[str, Any],
    fields: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Extract confidence scores from a parsed model output dictionary.

    Expects keys like ``<field>_confidence`` alongside field values.

    Args:
        parsed_output: Parsed model output dictionary.
        fields: Fields to look for; defaults to EXTRACTION_FIELDS.

    Returns:
        Dictionary mapping each field to its confidence in [0.0, 1.0].
    """
    if fields is None:
        fields = EXTRACTION_FIELDS
    scores: Dict[str, float] = {}
    for field in fields:
        key = f"{field}_confidence"
        raw = parsed_output.get(key, None)
        if raw is not None:
            try:
                scores[field] = float(np.clip(float(raw), 0.0, 1.0))
            except (ValueError, TypeError):
                scores[field] = 0.5
        else:
            # Infer confidence: 1.0 if field is present and non-null, else 0.0
            value = parsed_output.get(field)
            scores[field] = 1.0 if (value is not None and str(value).strip()) else 0.0
    return scores
