"""
DocVision-AI: Dataset Module
==============================
Handles dataset loading from HuggingFace (SROIE → CORD → synthetic fallback),
preprocessing, augmentation, and torch Dataset construction.

Pipeline:
  1. Attempt to load SROIE from HuggingFace Hub.
  2. On failure, attempt CORD.
  3. On failure, generate 300 realistic synthetic receipts/invoices.
  4. Apply image preprocessing and optional augmentation.
  5. Return train/val/test splits as torch Datasets.
"""

from __future__ import annotations

import io
import json
import os
import random
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.utils.data import Dataset

from src.utils import (
    EXTRACTION_FIELDS,
    ensure_dir,
    get_logger,
    load_yaml_config,
    normalize_field_value,
    save_json,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class DocumentSample:
    """Represents a single document sample with image and ground-truth labels.

    Attributes:
        image: PIL RGB image of the document.
        ground_truth: Dictionary of field → value ground-truth labels.
        ocr_text: Raw OCR text extracted from the document (optional).
        metadata: Additional metadata (source, split, image_path, etc.).
    """

    image: Image.Image
    ground_truth: Dict[str, Optional[str]]
    ocr_text: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the sample (excluding the PIL image) to a plain dict."""
        return {
            "ground_truth": self.ground_truth,
            "ocr_text": self.ocr_text,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Synthetic Data Generation
# ---------------------------------------------------------------------------

_MERCHANTS = [
    "QuickMart Superstore", "TechZone Electronics", "Green Leaf Pharmacy",
    "City Diner & Café", "BookWorld Emporium", "FreshFoods Organic",
    "AutoParts Express", "LuxStyle Fashion", "PetroChem Fuel Station",
    "HomeDecor Plus", "MediCare Clinic", "SunShine Bakery",
    "Premier Hotel & Suites", "CloudNet ISP", "GoldStar Jewellery",
    "Vista Real Estate", "SkyHigh Airlines", "OceanView Seafood",
    "MegaMall Shopping", "TechRepair Hub", "GreenEnergy Solutions",
    "ProFit Gym & Spa", "UrbanGrocer", "StarlightCinema", "BioPharm Labs",
    "NorthStar Consulting", "EasyRide Transport", "PureTaste Restaurant",
    "Digital Wave Media", "ArcticCool HVAC",
]

_CURRENCIES = ["USD", "EUR", "GBP", "INR", "AUD", "CAD", "SGD", "JPY", "AED", "CHF"]
_CUSTOMER_NAMES = [
    "John D. Smith", "Emily R. Johnson", "Michael A. Brown", "Sarah L. Davis",
    "David K. Wilson", "Laura M. Martinez", "James R. Taylor", "Jessica T. Lee",
    "Robert J. Harris", "Amanda C. White", "Christopher B. Clark", "Michelle N. Lewis",
    "Daniel F. Robinson", "Stephanie O. Walker", "Matthew P. Young",
]

_ITEM_NAMES = [
    "Product A", "Service Fee", "Consultation", "Item #1", "Premium Package",
    "Monthly Subscription", "Setup Fee", "Material Cost", "Labour Charge",
    "Professional Service", "Equipment Rental", "Software License",
    "Maintenance Contract", "Delivery Charge", "Installation Fee",
]


def _generate_invoice_number() -> str:
    """Generate a realistic-looking invoice number."""
    prefix = random.choice(["INV", "RCP", "BILL", "ORD", "TXN"])
    year = random.randint(2022, 2025)
    num = random.randint(1000, 99999)
    return f"{prefix}-{year}-{num:05d}"


def _generate_date() -> str:
    """Generate a random date string in DD/MM/YYYY or MM-DD-YYYY format."""
    day = random.randint(1, 28)
    month = random.randint(1, 12)
    year = random.randint(2022, 2025)
    fmt = random.choice([
        f"{day:02d}/{month:02d}/{year}",
        f"{month:02d}-{day:02d}-{year}",
        f"{year}-{month:02d}-{day:02d}",
        f"{day} {'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()[month-1]} {year}",
    ])
    return fmt


def _generate_amount(min_val: float = 10.0, max_val: float = 5000.0) -> str:
    """Generate a formatted monetary amount string."""
    amount = round(random.uniform(min_val, max_val), 2)
    return f"{amount:.2f}"


def _draw_receipt_image(data: Dict[str, str]) -> Image.Image:
    """Render a synthetic receipt/invoice as a PIL image.

    Args:
        data: Dictionary containing receipt fields.

    Returns:
        PIL RGB image of the rendered receipt.
    """
    width = random.randint(500, 700)
    height = random.randint(700, 1000)
    bg_color = random.randint(240, 255)
    image = Image.new("RGB", (width, height), (bg_color, bg_color, bg_color))
    draw = ImageDraw.Draw(image)

    # Try to use a system font; fall back to default
    try:
        font_large = ImageFont.truetype("arial.ttf", 20)
        font_medium = ImageFont.truetype("arial.ttf", 14)
        font_small = ImageFont.truetype("arial.ttf", 11)
    except (IOError, OSError):
        font_large = ImageFont.load_default()
        font_medium = ImageFont.load_default()
        font_small = ImageFont.load_default()

    # Header
    draw.rectangle([0, 0, width, 80], fill=(30, 60, 120))
    merchant = data.get("merchant_name", "MERCHANT")
    draw.text((width // 2 - 5, 20), merchant, fill=(255, 255, 255), font=font_large, anchor="mm")
    draw.text((width // 2 - 5, 55), "INVOICE / RECEIPT", fill=(200, 220, 255), font=font_small, anchor="mm")

    # Body
    y = 100
    line_h = 22
    text_color = (30, 30, 30)
    separator = "-" * int(width / 7)

    def _line(label: str, value: str, bold: bool = False) -> None:
        nonlocal y
        font = font_medium
        draw.text((20, y), label, fill=(80, 80, 80), font=font_small)
        draw.text((width - 20, y), value, fill=text_color if not bold else (10, 10, 10), font=font, anchor="ra")
        y += line_h

    draw.text((20, y), separator, fill=(150, 150, 150), font=font_small)
    y += line_h

    _line("Invoice No:", data.get("invoice_number", "N/A"))
    _line("Date:", data.get("date", "N/A"))
    if data.get("customer_name"):
        _line("Customer:", data["customer_name"])
    if data.get("id_number"):
        _line("ID / Ref:", data["id_number"])

    draw.text((20, y), separator, fill=(150, 150, 150), font=font_small)
    y += line_h + 5

    # Line items
    num_items = random.randint(2, 6)
    items_subtotal = 0.0
    for _ in range(num_items):
        item_name = random.choice(_ITEM_NAMES)
        qty = random.randint(1, 5)
        price = round(random.uniform(5.0, 200.0), 2)
        subtotal = qty * price
        items_subtotal += subtotal
        draw.text((20, y), f"{item_name} x{qty}", fill=(60, 60, 60), font=font_small)
        draw.text((width - 20, y), f"{subtotal:.2f}", fill=text_color, font=font_small, anchor="ra")
        y += line_h

    draw.text((20, y), separator, fill=(150, 150, 150), font=font_small)
    y += line_h

    # Totals
    currency = data.get("currency", "USD")
    tax_amount = float(data.get("tax_amount", "0.00"))
    total_amount = float(data.get("total_amount", "0.00"))

    _line("Subtotal:", f"{currency} {items_subtotal:.2f}")
    _line("Tax:", f"{currency} {tax_amount:.2f}")

    draw.rectangle([10, y - 2, width - 10, y + line_h + 4], fill=(30, 60, 120))
    draw.text((25, y), "TOTAL:", fill=(255, 255, 255), font=font_large)
    draw.text(
        (width - 25, y), f"{currency} {total_amount:.2f}",
        fill=(255, 255, 255), font=font_large, anchor="ra",
    )
    y += line_h + 10

    # Footer
    draw.text(
        (width // 2, height - 30),
        "Thank you for your business!",
        fill=(100, 100, 100), font=font_small, anchor="mm",
    )

    # Add subtle noise
    arr = np.array(image).astype(np.float32)
    noise = np.random.normal(0, 3, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def generate_synthetic_dataset(
    count: int = 300,
    output_dir: Optional[Path] = None,
) -> List[DocumentSample]:
    """Generate a fully synthetic dataset of receipt/invoice images.

    Args:
        count: Number of samples to generate.
        output_dir: If provided, saves images and JSONs to this directory.

    Returns:
        List of :class:`DocumentSample` objects.
    """
    logger.info("Generating %d synthetic receipt/invoice samples...", count)
    if output_dir:
        img_dir = ensure_dir(output_dir / "images")
        json_dir = ensure_dir(output_dir / "labels")

    samples: List[DocumentSample] = []
    for i in range(count):
        merchant = random.choice(_MERCHANTS)
        currency = random.choice(_CURRENCIES)
        tax_pct = random.uniform(0.05, 0.20)
        subtotal = round(random.uniform(20.0, 4000.0), 2)
        tax_amount = round(subtotal * tax_pct, 2)
        total_amount = round(subtotal + tax_amount, 2)
        has_customer = random.random() > 0.3
        has_id = random.random() > 0.5

        gt: Dict[str, Optional[str]] = {
            "merchant_name": merchant,
            "date": _generate_date(),
            "invoice_number": _generate_invoice_number(),
            "total_amount": str(total_amount),
            "tax_amount": str(tax_amount),
            "currency": currency,
            "customer_name": random.choice(_CUSTOMER_NAMES) if has_customer else None,
            "id_number": f"ID-{random.randint(100000, 999999)}" if has_id else None,
        }

        ocr_parts = [
            merchant,
            f"Invoice: {gt['invoice_number']}",
            f"Date: {gt['date']}",
            f"Total: {currency} {total_amount}",
            f"Tax: {currency} {tax_amount}",
        ]
        if gt["customer_name"]:
            ocr_parts.append(f"Customer: {gt['customer_name']}")
        if gt["id_number"]:
            ocr_parts.append(f"ID: {gt['id_number']}")
        ocr_text = "\n".join(ocr_parts)

        image = _draw_receipt_image({k: v or "" for k, v in gt.items()})

        metadata: Dict[str, Any] = {
            "source": "synthetic",
            "sample_id": f"syn_{i:04d}",
            "index": i,
        }

        if output_dir:
            img_path = img_dir / f"syn_{i:04d}.png"
            json_path = json_dir / f"syn_{i:04d}.json"
            image.save(img_path)
            save_json({"ground_truth": gt, "ocr_text": ocr_text, "metadata": metadata}, json_path)
            metadata["image_path"] = str(img_path)

        samples.append(DocumentSample(image=image, ground_truth=gt, ocr_text=ocr_text, metadata=metadata))

    logger.info("Synthetic dataset generation complete. %d samples created.", count)
    return samples


# ---------------------------------------------------------------------------
# HuggingFace Dataset Loaders
# ---------------------------------------------------------------------------


def _parse_sroie_sample(sample: Dict[str, Any]) -> Optional[DocumentSample]:
    """Parse a single SROIE sample from the HuggingFace dataset.

    Args:
        sample: Raw dataset row from the SROIE HF dataset.

    Returns:
        Parsed :class:`DocumentSample` or None if parsing fails.
    """
    try:
        image = sample.get("image")
        if image is None:
            return None
        if not isinstance(image, Image.Image):
            image = Image.open(io.BytesIO(image)).convert("RGB")
        else:
            image = image.convert("RGB")

        # SROIE label structure: entities dict with company, date, address, total
        entities = sample.get("entities", {})
        if isinstance(entities, str):
            try:
                entities = json.loads(entities)
            except json.JSONDecodeError:
                entities = {}

        gt: Dict[str, Optional[str]] = {
            "merchant_name": entities.get("company") or entities.get("merchant"),
            "date": entities.get("date"),
            "invoice_number": entities.get("invoice_number") or entities.get("invoice"),
            "total_amount": entities.get("total"),
            "tax_amount": entities.get("tax"),
            "currency": None,
            "customer_name": None,
            "id_number": None,
        }
        ocr_text = sample.get("ocr_text", sample.get("text", ""))
        return DocumentSample(image=image, ground_truth=gt, ocr_text=str(ocr_text),
                              metadata={"source": "sroie"})
    except Exception as exc:  # pylint: disable=broad-except
        logger.debug("SROIE sample parse error: %s", exc)
        return None


def _parse_cord_sample(sample: Dict[str, Any]) -> Optional[DocumentSample]:
    """Parse a single CORD sample from the HuggingFace dataset.

    Args:
        sample: Raw dataset row from the CORD HF dataset.

    Returns:
        Parsed :class:`DocumentSample` or None if parsing fails.
    """
    try:
        image = sample.get("image")
        if image is None:
            return None
        if not isinstance(image, Image.Image):
            image = Image.open(io.BytesIO(image)).convert("RGB")
        else:
            image = image.convert("RGB")

        ground_truth = sample.get("ground_truth", "{}")
        if isinstance(ground_truth, str):
            try:
                ground_truth = json.loads(ground_truth)
            except json.JSONDecodeError:
                ground_truth = {}

        gt_parse = ground_truth.get("gt_parse", ground_truth)
        gt: Dict[str, Optional[str]] = {
            "merchant_name": gt_parse.get("store_name"),
            "date": gt_parse.get("date"),
            "invoice_number": gt_parse.get("menu", {}).get("receipt_id") if isinstance(gt_parse.get("menu"), dict) else None,
            "total_amount": str(gt_parse.get("total", {}).get("total_price", "")) if isinstance(gt_parse.get("total"), dict) else None,
            "tax_amount": str(gt_parse.get("total", {}).get("total_etc", "")) if isinstance(gt_parse.get("total"), dict) else None,
            "currency": None,
            "customer_name": None,
            "id_number": None,
        }
        return DocumentSample(image=image, ground_truth=gt, ocr_text="",
                              metadata={"source": "cord"})
    except Exception as exc:  # pylint: disable=broad-except
        logger.debug("CORD sample parse error: %s", exc)
        return None


def load_hf_dataset(
    hf_path: str,
    split: str,
    parser_fn: Callable[[Dict[str, Any]], Optional[DocumentSample]],
    max_samples: Optional[int] = None,
) -> List[DocumentSample]:
    """Load and parse a HuggingFace dataset split.

    Args:
        hf_path: HuggingFace dataset path.
        split: Dataset split name (e.g., "train", "test").
        parser_fn: Function to convert a raw row into a :class:`DocumentSample`.
        max_samples: Optional cap on the number of samples loaded.

    Returns:
        List of parsed :class:`DocumentSample` objects.
    """
    from datasets import load_dataset  # type: ignore

    logger.info("Loading HuggingFace dataset '%s' split='%s'...", hf_path, split)
    raw_ds = load_dataset(hf_path, split=split, trust_remote_code=True)

    if max_samples:
        raw_ds = raw_ds.select(range(min(max_samples, len(raw_ds))))

    samples: List[DocumentSample] = []
    for row in raw_ds:
        parsed = parser_fn(dict(row))
        if parsed is not None:
            samples.append(parsed)

    logger.info("Loaded %d samples from '%s'.", len(samples), hf_path)
    return samples


# ---------------------------------------------------------------------------
# Image Augmentation
# ---------------------------------------------------------------------------


def apply_distortion(
    image: Image.Image,
    distortion_name: str,
    distortion_params: Optional[Dict[str, Any]] = None,
) -> Image.Image:
    """Apply a named distortion to a PIL image for robustness testing.

    Supported distortion names match those defined in ``data_config.yaml``.

    Args:
        image: Input PIL RGB image.
        distortion_name: Name of the distortion to apply.
        distortion_params: Optional parameters for the distortion.

    Returns:
        Distorted PIL image.
    """
    import cv2  # type: ignore

    if distortion_params is None:
        distortion_params = {}

    arr = np.array(image)

    if distortion_name == "clean":
        return image

    elif distortion_name == "rotated":
        angle = random.uniform(*distortion_params.get("angle_range", [-15, 15]))
        h, w = arr.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        arr = cv2.warpAffine(arr, M, (w, h), borderValue=(240, 240, 240))

    elif distortion_name == "low_resolution":
        scale = distortion_params.get("scale", 0.25)
        h, w = arr.shape[:2]
        small = cv2.resize(arr, (max(1, int(w * scale)), max(1, int(h * scale))))
        arr = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    elif distortion_name == "blurred":
        k = distortion_params.get("kernel_size", 7)
        sigma = distortion_params.get("sigma", 2.0)
        arr = cv2.GaussianBlur(arr, (k if k % 2 == 1 else k + 1, k if k % 2 == 1 else k + 1), sigma)

    elif distortion_name == "gaussian_noise":
        var = distortion_params.get("var", 500)
        noise = np.random.normal(0, var ** 0.5, arr.shape).astype(np.float32)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    elif distortion_name == "jpeg_compression":
        quality = distortion_params.get("quality", 20)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, enc = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), encode_param)
        arr = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    elif distortion_name == "brightness_shift":
        factor = distortion_params.get("factor", 0.6)
        arr = np.clip(arr.astype(np.float32) * (1 + factor), 0, 255).astype(np.uint8)

    elif distortion_name == "contrast_shift":
        factor = distortion_params.get("factor", -0.5)
        mean = arr.mean()
        arr = np.clip((arr.astype(np.float32) - mean) * (1 + factor) + mean, 0, 255).astype(np.uint8)

    elif distortion_name == "perspective_distortion":
        scale = distortion_params.get("scale", 0.15)
        h, w = arr.shape[:2]
        dx = int(w * scale)
        dy = int(h * scale)
        src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst_pts = np.float32([
            [random.randint(0, dx), random.randint(0, dy)],
            [w - random.randint(0, dx), random.randint(0, dy)],
            [w - random.randint(0, dx), h - random.randint(0, dy)],
            [random.randint(0, dx), h - random.randint(0, dy)],
        ])
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        arr = cv2.warpPerspective(arr, M, (w, h), borderValue=(240, 240, 240))

    elif distortion_name == "shadowed":
        intensity = distortion_params.get("shadow_intensity", 0.5)
        h, w = arr.shape[:2]
        shadow = np.ones((h, w, 3), dtype=np.float32)
        x1 = random.randint(0, w // 2)
        shadow[:, :x1] *= (1 - intensity)
        arr = np.clip(arr.astype(np.float32) * shadow, 0, 255).astype(np.uint8)

    elif distortion_name == "partially_occluded":
        frac = distortion_params.get("occlusion_fraction", 0.2)
        h, w = arr.shape[:2]
        oh = int(h * frac)
        ow = int(w * frac)
        y0 = random.randint(0, h - oh)
        x0 = random.randint(0, w - ow)
        arr[y0:y0 + oh, x0:x0 + ow] = 200  # Grey patch

    return Image.fromarray(arr)


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------


class DocumentDataset(Dataset):
    """PyTorch Dataset wrapping a list of :class:`DocumentSample` objects.

    Applies an optional transform to images and formats each item as a
    dict compatible with the VLM training collator.

    Args:
        samples: List of document samples.
        processor: HuggingFace processor for the VLM (tokeniser + image processor).
        prompt: Instruction prompt to prepend to each sample.
        augment: Whether to apply training-time augmentation.
        max_image_size: Resize images to this maximum dimension.
    """

    def __init__(
        self,
        samples: List[DocumentSample],
        processor: Any,
        prompt: str,
        augment: bool = False,
        max_image_size: int = 512,
    ) -> None:
        self.samples = samples
        self.processor = processor
        self.prompt = prompt
        self.augment = augment
        self.max_image_size = max_image_size
        logger.info("DocumentDataset created with %d samples (augment=%s).", len(samples), augment)

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_image(self, image: Image.Image) -> Image.Image:
        """Apply random training augmentation to an image."""
        import albumentations as A  # type: ignore
        import cv2  # type: ignore
        from albumentations.pytorch import ToTensorV2  # type: ignore

        transform = A.Compose([
            A.Rotate(limit=5, p=0.3, border_mode=cv2.BORDER_CONSTANT, value=(240, 240, 240)),
            A.GaussianBlur(blur_limit=3, p=0.2),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
            A.ImageCompression(quality_lower=70, quality_upper=100, p=0.2),
        ])
        arr = np.array(image)
        result = transform(image=arr)
        return Image.fromarray(result["image"])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image = sample.image.copy()

        # Resize
        w, h = image.size
        scale = self.max_image_size / max(w, h)
        if scale < 1.0:
            image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

        if self.augment:
            try:
                image = self._augment_image(image)
            except ImportError:
                pass  # albumentations not installed

        # Format ground truth as JSON string (the target answer)
        gt_clean = {k: v for k, v in sample.ground_truth.items() if k in EXTRACTION_FIELDS}
        answer = json.dumps(gt_clean, ensure_ascii=False)

        return {
            "image": image,
            "prompt": self.prompt,
            "answer": answer,
            "ground_truth": sample.ground_truth,
            "metadata": sample.metadata,
        }


# ---------------------------------------------------------------------------
# Dataset Factory
# ---------------------------------------------------------------------------


def build_dataset(
    data_cfg: Dict[str, Any],
    processor: Any,
    prompt: str,
    seed: int = 42,
) -> Tuple[DocumentDataset, DocumentDataset, DocumentDataset]:
    """Build train/val/test splits from SROIE, CORD, or synthetic data.

    The function attempts dataset sources in order:
      1. SROIE (HuggingFace)
      2. CORD (HuggingFace)
      3. Synthetic (generated locally)

    Args:
        data_cfg: Data configuration dictionary (from ``data_config.yaml``).
        processor: VLM processor used to initialise :class:`DocumentDataset`.
        prompt: Instruction prompt for the VLM.
        seed: Random seed for split reproducibility.

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset).
    """
    import random as rnd

    rnd.seed(seed)
    samples: List[DocumentSample] = []
    source = "synthetic"

    # 1. Attempt SROIE
    try:
        train_s = load_hf_dataset(
            data_cfg["sroie"]["hf_path"],
            data_cfg["sroie"]["hf_split_train"],
            _parse_sroie_sample,
        )
        test_s = load_hf_dataset(
            data_cfg["sroie"]["hf_path"],
            data_cfg["sroie"]["hf_split_test"],
            _parse_sroie_sample,
        )
        samples = train_s + test_s
        source = "sroie"
        logger.info("Using SROIE dataset (%d samples).", len(samples))
    except Exception as e:
        logger.warning("SROIE load failed: %s. Trying CORD...", e)

    # 2. Attempt CORD
    if not samples:
        try:
            for split_name in ["train", "validation", "test"]:
                key = f"hf_split_{split_name}"
                if key in data_cfg["cord"]:
                    cord_s = load_hf_dataset(
                        data_cfg["cord"]["hf_path"],
                        data_cfg["cord"][key],
                        _parse_cord_sample,
                    )
                    samples.extend(cord_s)
            source = "cord"
            logger.info("Using CORD dataset (%d samples).", len(samples))
        except Exception as e:
            logger.warning("CORD load failed: %s. Falling back to synthetic data.", e)

    # 3. Synthetic fallback
    if not samples:
        count = data_cfg.get("synthetic_count", 300)
        synthetic_dir = Path(data_cfg.get("synthetic_dir", "./data/synthetic"))
        samples = generate_synthetic_dataset(count=count, output_dir=synthetic_dir)
        source = "synthetic"

    # Shuffle and split
    rnd.shuffle(samples)
    n = len(samples)
    split_cfg = {"train": 0.80, "validation": 0.10, "test": 0.10}
    n_train = int(n * split_cfg["train"])
    n_val = int(n * split_cfg["validation"])

    train_samples = samples[:n_train]
    val_samples = samples[n_train:n_train + n_val]
    test_samples = samples[n_train + n_val:]

    logger.info(
        "Dataset splits — source=%s | train=%d | val=%d | test=%d",
        source, len(train_samples), len(val_samples), len(test_samples),
    )

    max_size = data_cfg.get("preprocessing", {}).get("max_image_size", 512)
    train_ds = DocumentDataset(train_samples, processor, prompt, augment=True, max_image_size=max_size)
    val_ds = DocumentDataset(val_samples, processor, prompt, augment=False, max_image_size=max_size)
    test_ds = DocumentDataset(test_samples, processor, prompt, augment=False, max_image_size=max_size)

    return train_ds, val_ds, test_ds
