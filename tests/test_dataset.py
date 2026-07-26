"""
Tests for src/dataset.py

Covers:
  - Synthetic dataset generation (count, fields, image validity)
  - DocumentSample structure
  - Image distortions
  - DocumentDataset __len__ and __getitem__
  - Field normalisation in ground truths
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from src.dataset import (
    DocumentDataset,
    DocumentSample,
    apply_distortion,
    generate_synthetic_dataset,
)
from src.utils import EXTRACTION_FIELDS


# ---------------------------------------------------------------------------
# Synthetic Generation Tests
# ---------------------------------------------------------------------------


class TestSyntheticDatasetGeneration:
    def test_correct_count(self) -> None:
        samples = generate_synthetic_dataset(count=5)
        assert len(samples) == 5

    def test_sample_type(self) -> None:
        samples = generate_synthetic_dataset(count=3)
        for sample in samples:
            assert isinstance(sample, DocumentSample)

    def test_image_is_pil_rgb(self) -> None:
        samples = generate_synthetic_dataset(count=3)
        for sample in samples:
            assert isinstance(sample.image, Image.Image)
            assert sample.image.mode == "RGB"

    def test_image_has_nonzero_size(self) -> None:
        samples = generate_synthetic_dataset(count=3)
        for sample in samples:
            w, h = sample.image.size
            assert w > 0 and h > 0

    def test_ground_truth_has_required_fields(self) -> None:
        samples = generate_synthetic_dataset(count=5)
        for sample in samples:
            for field in EXTRACTION_FIELDS:
                assert field in sample.ground_truth, f"Missing field: {field}"

    def test_merchant_name_populated(self) -> None:
        samples = generate_synthetic_dataset(count=10)
        merchants = [s.ground_truth["merchant_name"] for s in samples]
        assert all(m is not None and len(m) > 0 for m in merchants)

    def test_total_amount_is_numeric(self) -> None:
        samples = generate_synthetic_dataset(count=10)
        for sample in samples:
            total = sample.ground_truth.get("total_amount")
            if total:
                assert float(total) > 0

    def test_currency_is_valid(self) -> None:
        valid_currencies = {"USD", "EUR", "GBP", "INR", "AUD", "CAD", "SGD", "JPY", "AED", "CHF"}
        samples = generate_synthetic_dataset(count=10)
        for sample in samples:
            currency = sample.ground_truth.get("currency")
            if currency:
                assert currency in valid_currencies

    def test_ocr_text_is_string(self) -> None:
        samples = generate_synthetic_dataset(count=5)
        for sample in samples:
            assert isinstance(sample.ocr_text, str)

    def test_metadata_has_source(self) -> None:
        samples = generate_synthetic_dataset(count=3)
        for sample in samples:
            assert sample.metadata.get("source") == "synthetic"

    def test_saves_to_disk(self, tmp_path: Path) -> None:
        samples = generate_synthetic_dataset(count=3, output_dir=tmp_path)
        img_dir = tmp_path / "images"
        json_dir = tmp_path / "labels"
        assert img_dir.exists()
        assert json_dir.exists()
        assert len(list(img_dir.glob("*.png"))) == 3
        assert len(list(json_dir.glob("*.json"))) == 3


# ---------------------------------------------------------------------------
# DocumentSample Tests
# ---------------------------------------------------------------------------


class TestDocumentSample:
    def test_to_dict_excludes_image(self) -> None:
        img = Image.new("RGB", (100, 100))
        sample = DocumentSample(
            image=img,
            ground_truth={"merchant_name": "Test"},
            ocr_text="Test text",
            metadata={"source": "test"},
        )
        d = sample.to_dict()
        assert "image" not in d
        assert "ground_truth" in d
        assert "ocr_text" in d
        assert "metadata" in d


# ---------------------------------------------------------------------------
# Distortion Tests
# ---------------------------------------------------------------------------


class TestApplyDistortion:
    @pytest.fixture()
    def sample_image(self) -> Image.Image:
        arr = np.random.randint(200, 255, (300, 400, 3), dtype=np.uint8)
        return Image.fromarray(arr)

    def test_clean_returns_same_size(self, sample_image: Image.Image) -> None:
        result = apply_distortion(sample_image, "clean")
        assert result.size == sample_image.size

    def test_brightness_shift_changes_pixels(self, sample_image: Image.Image) -> None:
        result = apply_distortion(sample_image, "brightness_shift", {"factor": 0.3})
        arr_orig = np.array(sample_image)
        arr_result = np.array(result)
        assert not np.array_equal(arr_orig, arr_result)

    def test_low_resolution_preserves_size(self, sample_image: Image.Image) -> None:
        result = apply_distortion(sample_image, "low_resolution", {"scale": 0.25})
        # Should return to original size after upscaling
        assert result.size == sample_image.size

    def test_shadowed_creates_pil_image(self, sample_image: Image.Image) -> None:
        result = apply_distortion(sample_image, "shadowed", {"shadow_intensity": 0.4})
        assert isinstance(result, Image.Image)

    def test_partially_occluded_creates_pil_image(self, sample_image: Image.Image) -> None:
        result = apply_distortion(sample_image, "partially_occluded", {"occlusion_fraction": 0.2})
        assert isinstance(result, Image.Image)

    def test_perspective_distortion_output_size(self, sample_image: Image.Image) -> None:
        result = apply_distortion(sample_image, "perspective_distortion", {"scale": 0.1})
        assert result.size == sample_image.size

    def test_gaussian_noise_changes_pixels(self, sample_image: Image.Image) -> None:
        result = apply_distortion(sample_image, "gaussian_noise", {"var": 100})
        arr_orig = np.array(sample_image)
        arr_result = np.array(result)
        assert not np.array_equal(arr_orig, arr_result)

    def test_jpeg_compression_changes_pixels(self, sample_image: Image.Image) -> None:
        result = apply_distortion(sample_image, "jpeg_compression", {"quality": 10})
        arr_orig = np.array(sample_image)
        arr_result = np.array(result)
        # JPEG at quality 10 should produce visible differences
        assert not np.array_equal(arr_orig, arr_result)


# ---------------------------------------------------------------------------
# DocumentDataset Tests
# ---------------------------------------------------------------------------


class TestDocumentDataset:
    @pytest.fixture()
    def mock_samples(self) -> list:
        samples = generate_synthetic_dataset(count=10)
        return samples

    @pytest.fixture()
    def mock_processor(self) -> MagicMock:
        processor = MagicMock()
        processor.tokenizer = MagicMock()
        return processor

    def test_length(self, mock_samples: list, mock_processor: MagicMock) -> None:
        ds = DocumentDataset(mock_samples, mock_processor, "Extract fields.")
        assert len(ds) == 10

    def test_getitem_returns_dict(self, mock_samples: list, mock_processor: MagicMock) -> None:
        ds = DocumentDataset(mock_samples, mock_processor, "Extract fields.")
        item = ds[0]
        assert isinstance(item, dict)
        assert "image" in item
        assert "prompt" in item
        assert "answer" in item
        assert "ground_truth" in item

    def test_image_is_pil(self, mock_samples: list, mock_processor: MagicMock) -> None:
        ds = DocumentDataset(mock_samples, mock_processor, "Extract fields.")
        item = ds[0]
        assert isinstance(item["image"], Image.Image)

    def test_answer_is_valid_json(self, mock_samples: list, mock_processor: MagicMock) -> None:
        import json
        ds = DocumentDataset(mock_samples, mock_processor, "Extract fields.")
        for i in range(len(ds)):
            item = ds[i]
            parsed = json.loads(item["answer"])
            assert isinstance(parsed, dict)

    def test_image_resized_to_max(self, mock_samples: list, mock_processor: MagicMock) -> None:
        ds = DocumentDataset(mock_samples, mock_processor, "Extract fields.", max_image_size=128)
        item = ds[0]
        img = item["image"]
        assert max(img.size) <= 128
