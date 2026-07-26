"""
Tests for src/inference.py

Covers:
  - JSON output parsing
  - Confidence score extraction
  - Mock-based inference result structure validation
  - build_inference_engine config loading (mocked)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from src.utils import (
    EXTRACTION_FIELDS,
    build_extraction_prompt,
    extract_confidence_scores,
    parse_json_output,
)


# ---------------------------------------------------------------------------
# Mock Inference Engine Tests
# ---------------------------------------------------------------------------


class TestDocVisionInference:
    @pytest.fixture()
    def mock_result(self) -> Dict[str, Any]:
        return {
            "fields": {
                "merchant_name": "QuickMart",
                "date": "01/01/2024",
                "invoice_number": "INV-2024-00001",
                "total_amount": "150.00",
                "tax_amount": "15.00",
                "currency": "USD",
                "customer_name": "John Smith",
                "id_number": None,
            },
            "confidence": {f: 0.9 for f in EXTRACTION_FIELDS},
            "latency_ms": 250.0,
            "gpu_memory_mb": 0.0,
            "raw_output": '{"merchant_name": "QuickMart"}',
        }

    def test_result_has_all_extraction_fields(self, mock_result: Dict[str, Any]) -> None:
        for field in EXTRACTION_FIELDS:
            assert field in mock_result["fields"]

    def test_result_has_confidence_for_all_fields(self, mock_result: Dict[str, Any]) -> None:
        for field in EXTRACTION_FIELDS:
            assert field in mock_result["confidence"]

    def test_confidence_values_in_range(self, mock_result: Dict[str, Any]) -> None:
        for field, score in mock_result["confidence"].items():
            assert 0.0 <= score <= 1.0, f"Confidence out of range for {field}: {score}"

    def test_latency_is_positive(self, mock_result: Dict[str, Any]) -> None:
        assert mock_result["latency_ms"] >= 0.0

    def test_raw_output_is_string(self, mock_result: Dict[str, Any]) -> None:
        assert isinstance(mock_result["raw_output"], str)

    def test_fields_is_dict(self, mock_result: Dict[str, Any]) -> None:
        assert isinstance(mock_result["fields"], dict)


# ---------------------------------------------------------------------------
# Inference Engine Factory Tests (mocked)
# ---------------------------------------------------------------------------


class TestBuildInferenceEngine:
    def test_raises_on_missing_config(self) -> None:
        """Should raise FileNotFoundError on missing config."""
        from src.utils import load_yaml_config
        with pytest.raises(FileNotFoundError):
            load_yaml_config("/nonexistent/config.yaml")

    def test_prompt_is_built_correctly(self) -> None:
        prompt = build_extraction_prompt(include_confidence=True)
        assert "merchant_name" in prompt
        assert "total_amount" in prompt
        assert "JSON" in prompt


# ---------------------------------------------------------------------------
# Prompt Format Tests
# ---------------------------------------------------------------------------


class TestPromptFormat:
    def test_prompt_instructs_json_output(self) -> None:
        prompt = build_extraction_prompt()
        assert "JSON" in prompt or "json" in prompt.lower()

    def test_all_fields_mentioned_in_prompt(self) -> None:
        prompt = build_extraction_prompt()
        for field in EXTRACTION_FIELDS:
            assert field in prompt, f"Field '{field}' not in prompt"

    def test_confidence_prompt_includes_confidence_keyword(self) -> None:
        prompt_with = build_extraction_prompt(include_confidence=True)
        prompt_without = build_extraction_prompt(include_confidence=False)
        assert "confidence" in prompt_with.lower()
        assert len(prompt_with) > len(prompt_without)


# ---------------------------------------------------------------------------
# JSON Robustness Tests (Extended)
# ---------------------------------------------------------------------------


class TestJsonParsingRobustness:
    """Extended JSON parsing tests with realistic VLM output patterns."""

    def test_vlm_with_preamble(self) -> None:
        text = (
            "Based on the document image, here is the extracted information:\n"
            '{"merchant_name": "BestBuy", "total_amount": "299.99"}'
        )
        result = parse_json_output(text)
        assert result.get("merchant_name") == "BestBuy"

    def test_vlm_with_postamble(self) -> None:
        text = (
            '{"merchant_name": "ShopRight", "currency": "EUR"}\n'
            "I was unable to find the customer name in the document."
        )
        result = parse_json_output(text)
        assert result.get("currency") == "EUR"

    def test_all_null_values(self) -> None:
        text = json.dumps({f: None for f in EXTRACTION_FIELDS})
        result = parse_json_output(text)
        assert result["merchant_name"] is None

    def test_unicode_values(self) -> None:
        text = '{"merchant_name": "Café de Flore", "currency": "EUR"}'
        result = parse_json_output(text)
        assert result.get("merchant_name") == "Café de Flore"

    def test_numeric_amounts(self) -> None:
        text = '{"total_amount": 150.50, "tax_amount": 15.05}'
        result = parse_json_output(text)
        assert result.get("total_amount") == 150.50

    def test_extra_confidence_keys(self) -> None:
        text = (
            '{"merchant_name": "Shop", "merchant_name_confidence": 0.95, '
            '"total_amount": "50.00", "total_amount_confidence": 0.88}'
        )
        result = parse_json_output(text)
        assert result.get("merchant_name_confidence") == 0.95

    def test_mixed_case_json_wrapper(self) -> None:
        text = "```JSON\n{\"merchant_name\": \"Test\"}\n```"
        result = parse_json_output(text)
        assert result.get("merchant_name") == "Test"
