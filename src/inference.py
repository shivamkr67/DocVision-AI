"""
DocVision-AI: Inference Module
================================
Provides a production-ready inference pipeline for structured field
extraction from document images using a quantised, LoRA-adapted VLM.

Pipeline:
  Image → Resize → VLM Processor → Model Generate → JSON Parse → Fields + Confidence
"""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from PIL import Image

from src.utils import (
    EXTRACTION_FIELDS,
    Timer,
    build_extraction_prompt,
    extract_confidence_scores,
    get_gpu_memory_reserved_mb,
    get_logger,
    get_model_size_mb,
    load_image,
    load_yaml_config,
    parse_json_output,
    resize_image,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Model Loader
# ---------------------------------------------------------------------------


def load_model_and_processor(
    model_cfg: Dict[str, Any],
    lora_checkpoint: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Load the VLM (Qwen2-VL or fallback moondream2) with optional 4-bit quantisation
    and LoRA adapter weights.

    Args:
        model_cfg: Model configuration dict (from ``model_config.yaml``).
        lora_checkpoint: Optional path to a PEFT LoRA checkpoint directory to merge.

    Returns:
        Tuple of (model, processor).
    """
    from transformers import AutoProcessor, BitsAndBytesConfig  # type: ignore

    quant_cfg = model_cfg.get("quantization", {})
    use_quant = quant_cfg.get("enabled", True)

    bnb_config = None
    if use_quant:
        try:
            import bitsandbytes  # noqa: F401 – just verify availability

            compute_dtype_str = quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16")
            compute_dtype = getattr(torch, compute_dtype_str, torch.bfloat16)
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
                bnb_4bit_use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
            )
            logger.info("4-bit BitsAndBytes quantisation enabled.")
        except ImportError:
            logger.warning("bitsandbytes not available; loading model in fp32/bf16.")
            bnb_config = None

    model_id = model_cfg.get("primary", "Qwen/Qwen2-VL-2B-Instruct")
    cache_dir = model_cfg.get("cache_dir", None)

    # --- Attempt primary model ---
    model = _try_load_model(model_id, bnb_config, cache_dir, model_cfg)
    if model is None:
        fallback_id = model_cfg.get("fallback", "vikhyatk/moondream2")
        logger.warning("Primary model failed; trying fallback: %s", fallback_id)
        model = _try_load_model(fallback_id, bnb_config, cache_dir, model_cfg)
        model_id = fallback_id

    if model is None:
        raise RuntimeError("Both primary and fallback models failed to load.")

    # --- Load processor ---
    processor = AutoProcessor.from_pretrained(
        model_id,
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        cache_dir=cache_dir,
    )

    # --- Attach LoRA adapter if requested ---
    if lora_checkpoint and Path(lora_checkpoint).exists():
        from peft import PeftModel  # type: ignore

        logger.info("Loading LoRA adapter from: %s", lora_checkpoint)
        model = PeftModel.from_pretrained(model, lora_checkpoint)
        model = model.merge_and_unload()
        logger.info("LoRA adapter merged and unloaded.")

    model.eval()
    trainable, total = _count_params(model)
    logger.info(
        "Model loaded: %s | trainable=%s | total=%s | size=%.1f MB",
        model_id, f"{trainable:,}", f"{total:,}", get_model_size_mb(model),
    )
    return model, processor


def _try_load_model(
    model_id: str,
    bnb_config: Any,
    cache_dir: Optional[str],
    model_cfg: Dict[str, Any],
) -> Optional[Any]:
    """Attempt to load a causal LM / VLM, returning None on any error."""
    from transformers import AutoModelForCausalLM, Qwen2VLForConditionalGeneration  # type: ignore

    kwargs: Dict[str, Any] = {
        "trust_remote_code": model_cfg.get("trust_remote_code", True),
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
    }
    if bnb_config is not None:
        kwargs["quantization_config"] = bnb_config
    if cache_dir:
        kwargs["cache_dir"] = cache_dir

    try:
        if "Qwen2-VL" in model_id or "qwen2-vl" in model_id.lower():
            model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        logger.info("Successfully loaded model: %s", model_id)
        return model
    except Exception as exc:
        logger.error("Failed to load model '%s': %s", model_id, exc)
        return None


def _count_params(model: Any) -> Tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


# ---------------------------------------------------------------------------
# Inference Engine
# ---------------------------------------------------------------------------


class DocVisionInference:
    """Production inference engine for document field extraction.

    Wraps a Vision-Language Model and its processor to provide a clean
    interface for extracting structured JSON from document images.

    Args:
        model: Loaded VLM model (already on device, optionally quantised).
        processor: Corresponding HuggingFace processor.
        model_cfg: Model configuration dict.
        device: Torch device override. If None, inferred automatically.
    """

    def __init__(
        self,
        model: Any,
        processor: Any,
        model_cfg: Dict[str, Any],
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.processor = processor
        self.model_cfg = model_cfg
        self.device = device or (
            next(model.parameters()).device if hasattr(model, "parameters") else torch.device("cpu")
        )
        self.prompt = build_extraction_prompt(include_confidence=True)
        self.gen_cfg = model_cfg.get("generation", {})
        self.image_cfg = model_cfg.get("image", {})

    @torch.no_grad()
    def extract(
        self,
        image: Union[str, Path, Image.Image],
    ) -> Dict[str, Any]:
        """Extract structured fields from a single document image.

        Args:
            image: Input as a file path string, :class:`Path`, or PIL image.

        Returns:
            Dictionary with keys:
              - ``fields``: Extracted field values.
              - ``confidence``: Per-field confidence scores.
              - ``raw_output``: Raw model text output.
              - ``latency_ms``: Inference time in milliseconds.
              - ``gpu_memory_mb``: Peak GPU memory used.
        """
        # --- Prepare image ---
        if isinstance(image, (str, Path)):
            pil_image = load_image(image)
        else:
            pil_image = image.convert("RGB")

        max_pixels = self.image_cfg.get("max_pixels", 1003520)
        min_pixels = self.image_cfg.get("min_pixels", 3136)

        # --- Build conversation input ---
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": pil_image,
                        "max_pixels": max_pixels,
                        "min_pixels": min_pixels,
                    },
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]

        # --- Tokenise ---
        try:
            from qwen_vl_utils import process_vision_info  # type: ignore

            text_input = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text_input],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
        except ImportError:
            # Fallback for processors without qwen_vl_utils
            inputs = self._fallback_processor(pil_image)

        inputs = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}

        # --- Generate ---
        gpu_before = get_gpu_memory_reserved_mb()
        with Timer() as timer:
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.gen_cfg.get("max_new_tokens", 512),
                do_sample=self.gen_cfg.get("do_sample", False),
                temperature=self.gen_cfg.get("temperature", 0.1),
                repetition_penalty=self.gen_cfg.get("repetition_penalty", 1.1),
                pad_token_id=self.processor.tokenizer.pad_token_id or 0,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )
        latency_ms = timer.elapsed * 1000
        gpu_after = get_gpu_memory_reserved_mb()

        # --- Decode ---
        input_len = inputs.get("input_ids", torch.empty(1, 0)).shape[-1]
        new_tokens = generated_ids[:, input_len:]
        raw_output = self.processor.batch_decode(
            new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0]

        # --- Parse JSON ---
        parsed = parse_json_output(raw_output)
        fields = {f: parsed.get(f) for f in EXTRACTION_FIELDS}
        confidence = extract_confidence_scores(parsed, EXTRACTION_FIELDS)

        return {
            "fields": fields,
            "confidence": confidence,
            "raw_output": raw_output,
            "latency_ms": round(latency_ms, 2),
            "gpu_memory_mb": round(gpu_after - gpu_before, 2),
        }

    def _fallback_processor(self, image: Image.Image) -> Dict[str, Any]:
        """Fallback tokenisation for processors that accept image + text directly."""
        text = f"<image>\n{self.prompt}"
        inputs = self.processor(text=text, images=[image], return_tensors="pt", padding=True)
        return dict(inputs)

    @torch.no_grad()
    def batch_extract(
        self,
        images: List[Union[str, Path, Image.Image]],
        show_progress: bool = True,
    ) -> List[Dict[str, Any]]:
        """Run inference on a batch of images sequentially.

        Args:
            images: List of image inputs (paths or PIL images).
            show_progress: If True, log progress every 10 samples.

        Returns:
            List of extraction result dictionaries.
        """
        results = []
        for i, image in enumerate(images):
            if show_progress and i % 10 == 0:
                logger.info("Batch inference: %d/%d", i, len(images))
            result = self.extract(image)
            results.append(result)
        return results

    def free_memory(self) -> None:
        """Release GPU memory held by the model."""
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Factory / Entry Point
# ---------------------------------------------------------------------------


def build_inference_engine(
    config_path: Union[str, Path] = "configs/model_config.yaml",
    lora_checkpoint: Optional[str] = None,
) -> "DocVisionInference":
    """Convenience factory to build a :class:`DocVisionInference` from a config file.

    Args:
        config_path: Path to ``model_config.yaml``.
        lora_checkpoint: Optional LoRA checkpoint directory to load.

    Returns:
        Initialised :class:`DocVisionInference` instance.
    """
    config = load_yaml_config(config_path)
    model_cfg = config.get("model", config)
    model, processor = load_model_and_processor(model_cfg, lora_checkpoint=lora_checkpoint)
    return DocVisionInference(model=model, processor=processor, model_cfg=config)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="DocVision-AI Inference — extract structured fields from document images."
    )
    parser.add_argument("image", type=str, help="Path to the input document image.")
    parser.add_argument(
        "--config", type=str, default="configs/model_config.yaml",
        help="Path to model_config.yaml."
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to LoRA checkpoint directory (optional)."
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Save extraction result to this JSON file."
    )
    args = parser.parse_args()

    engine = build_inference_engine(args.config, lora_checkpoint=args.checkpoint)
    result = engine.extract(args.image)

    print("\n" + "=" * 60)
    print("DocVision-AI — Extraction Result")
    print("=" * 60)
    print(json.dumps(result["fields"], indent=2))
    print(f"\nConfidence scores:")
    for field, score in result["confidence"].items():
        print(f"  {field:<20}: {score:.3f}")
    print(f"\nLatency: {result['latency_ms']:.1f} ms")
    print(f"GPU Memory: {result['gpu_memory_mb']:.1f} MB")

    if args.output:
        from src.utils import save_json
        save_json(result, args.output)
        print(f"\nResult saved to: {args.output}")
