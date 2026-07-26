"""
Tests for src/utils.py

Covers:
  - YAML config loading
  - JSON parsing (clean, fenced, malformed)
  - Field accuracy computation
  - Exact-match computation
  - Precision/Recall/F1 computation
  - Confidence score extraction
  - Timer context manager
  - Image utilities
  - normalize_field_value edge cases
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from src.utils import (
    EXTRACTION_FIELDS,
    Timer,
    build_extraction_prompt,
    compute_exact_match,
    compute_field_accuracy,
    compute_precision_recall_f1,
    ensure_dir,
    extract_confidence_scores,
    load_yaml_config,
    normalize_field_value,
    parse_json_output,
    pil_to_numpy,
    numpy_to_pil,
    resize_image,
    save_json,
    load_json,
    set_seed,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_predictions() -> List[Dict[str, Any]]:
    return [
        {
            "merchant_name": "QuickMart",
            "date": "01/01/2024",
            "invoice_number": "INV-001",
            "total_amount": "100.00",
            "tax_amount": "10.00",
            "currency": "USD",
            "customer_name": "John Smith",
            "id_number": None,
        },
        {
            "merchant_name": "TechZone",
            "date": "02/02/2024",
            "invoice_number": "WRONG",
            "total_amount": "200.00",
            "tax_amount": "20.00",
            "currency": "EUR",
            "customer_name": None,
            "id_number": None,
        },
    ]


@pytest.fixture()
def sample_ground_truths() -> List[Dict[str, Any]]:
    return [
        {
            "merchant_name": "QuickMart",
            "date": "01/01/2024",
            "invoice_number": "INV-001",
            "total_amount": "100.00",
            "tax_amount": "10.00",
            "currency": "USD",
            "customer_name": "John Smith",
            "id_number": None,
        },
        {
            "merchant_name": "TechZone",
            "date": "02/02/2024",
            "invoice_number": "INV-002",  # Mismatch
            "total_amount": "200.00",
            "tax_amount": "20.00",
            "currency": "EUR",
            "customer_name": None,
            "id_number": None,
        },
    ]


@pytest.fixture()
def tmp_yaml(tmp_path: Path) -> Path:
    config = {"model": {"primary": "test-model"}, "lora": {"rank": 8}}
    yaml_path = tmp_path / "test_config.yaml"
    import yaml
    yaml_path.write_text(yaml.dump(config))
    return yaml_path


@pytest.fixture()
def rgb_image() -> Image.Image:
    arr = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
    return Image.fromarray(arr)


# ---------------------------------------------------------------------------
# YAML Config Tests
# ---------------------------------------------------------------------------


class TestLoadYamlConfig:
    def test_load_valid_config(self, tmp_yaml: Path) -> None:
        cfg = load_yaml_config(tmp_yaml)
        assert cfg["model"]["primary"] == "test-model"
        assert cfg["lora"]["rank"] == 8

    def test_raises_on_missing_file(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_yaml_config("/nonexistent/path/config.yaml")

    def test_accepts_path_object(self, tmp_yaml: Path) -> None:
        cfg = load_yaml_config(Path(tmp_yaml))
        assert isinstance(cfg, dict)


# ---------------------------------------------------------------------------
# JSON Parsing Tests
# ---------------------------------------------------------------------------


class TestParseJsonOutput:
    def test_clean_json(self) -> None:
        text = '{"merchant_name": "QuickMart", "total_amount": "100.00"}'
        result = parse_json_output(text)
        assert result["merchant_name"] == "QuickMart"
        assert result["total_amount"] == "100.00"

    def test_json_in_markdown_fence(self) -> None:
        text = '```json\n{"merchant_name": "TechZone"}\n```'
        result = parse_json_output(text)
        assert result["merchant_name"] == "TechZone"

    def test_json_with_trailing_text(self) -> None:
        text = 'Here is the extracted JSON:\n{"currency": "USD"}\nHope this helps!'
        result = parse_json_output(text)
        assert result["currency"] == "USD"

    def test_json_with_trailing_comma(self) -> None:
        text = '{"merchant_name": "Store", "date": "2024-01-01",}'
        result = parse_json_output(text)
        assert result["merchant_name"] == "Store"

    def test_returns_empty_dict_on_failure(self) -> None:
        result = parse_json_output("This is not JSON at all.")
        assert result == {}

    def test_empty_string(self) -> None:
        result = parse_json_output("")
        assert result == {}

    def test_nested_json(self) -> None:
        text = '{"fields": {"merchant_name": "Shop"}, "extra": true}'
        result = parse_json_output(text)
        assert isinstance(result, dict)


# ---------------------------------------------------------------------------
# Normalisation Tests
# ---------------------------------------------------------------------------


class TestNormalizeFieldValue:
    def test_strips_whitespace(self) -> None:
        assert normalize_field_value("  QuickMart  ") == "quickmart"

    def test_lowercases(self) -> None:
        assert normalize_field_value("QUICKMART") == "quickmart"

    def test_handles_none(self) -> None:
        assert normalize_field_value(None) == ""

    def test_handles_integer(self) -> None:
        assert normalize_field_value(100) == "100"

    def test_handles_float(self) -> None:
        assert normalize_field_value(100.50) == "100.5"

    def test_collapses_whitespace(self) -> None:
        assert normalize_field_value("John   D   Smith") == "john d smith"


# ---------------------------------------------------------------------------
# Metrics Tests
# ---------------------------------------------------------------------------


class TestComputeFieldAccuracy:
    def test_perfect_match(self, sample_predictions: Any, sample_ground_truths: Any) -> None:
        # Use ground truths as both preds and truths
        acc = compute_field_accuracy(sample_ground_truths, sample_ground_truths)
        assert acc["overall"] == 1.0

    def test_partial_match(
        self, sample_predictions: Any, sample_ground_truths: Any
    ) -> None:
        acc = compute_field_accuracy(sample_predictions, sample_ground_truths)
        # invoice_number mismatch on second sample
        assert acc["invoice_number"] < 1.0
        assert 0.0 <= acc["overall"] <= 1.0

    def test_zero_match(self) -> None:
        preds = [{"merchant_name": "WRONG"} for _ in range(5)]
        gts = [{"merchant_name": "CORRECT"} for _ in range(5)]
        acc = compute_field_accuracy(preds, gts, fields=["merchant_name"])
        assert acc["merchant_name"] == 0.0

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_field_accuracy([{}], [{}, {}])

    def test_overall_key_present(self, sample_predictions: Any, sample_ground_truths: Any) -> None:
        acc = compute_field_accuracy(sample_predictions, sample_ground_truths)
        assert "overall" in acc


class TestComputeExactMatch:
    def test_perfect_exact_match(self, sample_ground_truths: Any) -> None:
        em = compute_exact_match(sample_ground_truths, sample_ground_truths)
        assert em == 1.0

    def test_no_exact_match(
        self, sample_predictions: Any, sample_ground_truths: Any
    ) -> None:
        em = compute_exact_match(sample_predictions, sample_ground_truths)
        # Second sample has wrong invoice number
        assert em < 1.0

    def test_empty_lists(self) -> None:
        assert compute_exact_match([], []) == 0.0


class TestComputePrecisionRecallF1:
    def test_perfect_metrics(self, sample_ground_truths: Any) -> None:
        prf = compute_precision_recall_f1(sample_ground_truths, sample_ground_truths)
        assert prf["precision"] > 0.0
        assert prf["recall"] > 0.0
        assert prf["f1"] > 0.0

    def test_returns_all_keys(self, sample_predictions: Any, sample_ground_truths: Any) -> None:
        prf = compute_precision_recall_f1(sample_predictions, sample_ground_truths)
        assert "precision" in prf
        assert "recall" in prf
        assert "f1" in prf

    def test_values_in_range(self, sample_predictions: Any, sample_ground_truths: Any) -> None:
        prf = compute_precision_recall_f1(sample_predictions, sample_ground_truths)
        for key in ["precision", "recall", "f1"]:
            assert 0.0 <= prf[key] <= 1.0


# ---------------------------------------------------------------------------
# Confidence Extraction Tests
# ---------------------------------------------------------------------------


class TestExtractConfidenceScores:
    def test_extracts_confidence_keys(self) -> None:
        parsed = {
            "merchant_name": "Shop",
            "merchant_name_confidence": 0.92,
            "total_amount": "100",
            "total_amount_confidence": 0.85,
        }
        scores = extract_confidence_scores(parsed, ["merchant_name", "total_amount"])
        assert scores["merchant_name"] == pytest.approx(0.92, abs=0.01)
        assert scores["total_amount"] == pytest.approx(0.85, abs=0.01)

    def test_infers_confidence_from_value(self) -> None:
        parsed = {"merchant_name": "Shop", "total_amount": None}
        scores = extract_confidence_scores(parsed, ["merchant_name", "total_amount"])
        assert scores["merchant_name"] == 1.0
        assert scores["total_amount"] == 0.0

    def test_clips_confidence_above_one(self) -> None:
        parsed = {"merchant_name": "Shop", "merchant_name_confidence": 1.5}
        scores = extract_confidence_scores(parsed, ["merchant_name"])
        assert scores["merchant_name"] <= 1.0


# ---------------------------------------------------------------------------
# Timer Tests
# ---------------------------------------------------------------------------


class TestTimer:
    def test_elapsed_is_positive(self) -> None:
        import time
        with Timer() as t:
            time.sleep(0.01)
        assert t.elapsed >= 0.005

    def test_nested_timers(self) -> None:
        import time
        with Timer() as outer:
            with Timer() as inner:
                time.sleep(0.01)
        assert outer.elapsed >= inner.elapsed


# ---------------------------------------------------------------------------
# Image Utility Tests
# ---------------------------------------------------------------------------


class TestImageUtils:
    def test_resize_reduces_large_image(self, rgb_image: Image.Image) -> None:
        large = rgb_image.resize((2000, 3000))
        resized = resize_image(large, max_size=512)
        assert max(resized.size) <= 512

    def test_resize_preserves_small_image(self, rgb_image: Image.Image) -> None:
        small = rgb_image.resize((100, 100))
        resized = resize_image(small, max_size=512)
        assert resized.size == (100, 100)

    def test_pil_to_numpy_shape(self, rgb_image: Image.Image) -> None:
        arr = pil_to_numpy(rgb_image)
        assert arr.shape == (rgb_image.height, rgb_image.width, 3)
        assert arr.dtype == np.uint8

    def test_numpy_to_pil_roundtrip(self, rgb_image: Image.Image) -> None:
        arr = pil_to_numpy(rgb_image)
        recovered = numpy_to_pil(arr)
        assert recovered.size == rgb_image.size
        assert recovered.mode == "RGB"


# ---------------------------------------------------------------------------
# File I/O Tests
# ---------------------------------------------------------------------------


class TestFileIO:
    def test_save_and_load_json(self, tmp_path: Path) -> None:
        data = {"key": "value", "number": 42, "list": [1, 2, 3]}
        path = tmp_path / "test.json"
        save_json(data, path)
        loaded = load_json(path)
        assert loaded == data

    def test_ensure_dir_creates_nested(self, tmp_path: Path) -> None:
        target = tmp_path / "a" / "b" / "c"
        result = ensure_dir(target)
        assert target.exists()
        assert result == target


# ---------------------------------------------------------------------------
# Prompt Building Tests
# ---------------------------------------------------------------------------


class TestBuildExtractionPrompt:
    def test_contains_all_fields(self) -> None:
        prompt = build_extraction_prompt()
        for field in EXTRACTION_FIELDS:
            assert field in prompt

    def test_with_confidence(self) -> None:
        prompt = build_extraction_prompt(include_confidence=True)
        assert "confidence" in prompt.lower()

    def test_without_confidence(self) -> None:
        prompt = build_extraction_prompt(include_confidence=False)
        # Should still be a valid non-empty string
        assert len(prompt) > 50


# ---------------------------------------------------------------------------
# Reproducibility Tests
# ---------------------------------------------------------------------------


class TestSetSeed:
    def test_deterministic_random(self) -> None:
        import random
        set_seed(42)
        vals_a = [random.random() for _ in range(10)]
        set_seed(42)
        vals_b = [random.random() for _ in range(10)]
        assert vals_a == vals_b

    def test_numpy_determinism(self) -> None:
        set_seed(123)
        arr_a = np.random.rand(5)
        set_seed(123)
        arr_b = np.random.rand(5)
        np.testing.assert_array_equal(arr_a, arr_b)
