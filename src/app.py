"""
DocVision-AI: Gradio Web Demo
================================
Interactive Gradio interface for document field extraction.

Features:
  - Image upload (drag-and-drop or file browser)
  - Real-time structured JSON extraction
  - Per-field confidence score display
  - Side-by-side field highlight visualisation
  - Inference latency and GPU memory reporting
  - Example images for quick demonstration
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# ---------------------------------------------------------------------------
# Lazy model loading (global singleton)
# ---------------------------------------------------------------------------

_engine: Optional[Any] = None


def _get_engine() -> Any:
    """Lazy-load the inference engine (once) on first call."""
    global _engine
    if _engine is None:
        from src.inference import build_inference_engine

        config_path = os.environ.get("MODEL_CONFIG", "configs/model_config.yaml")
        checkpoint = os.environ.get("LORA_CHECKPOINT", None)
        _engine = build_inference_engine(config_path, lora_checkpoint=checkpoint)
    return _engine


# ---------------------------------------------------------------------------
# Core Inference Function
# ---------------------------------------------------------------------------


def extract_from_image(
    image: Any,
    show_confidence: bool = True,
) -> Tuple[str, str, str]:
    """Run document extraction on a Gradio image upload.

    Args:
        image: PIL image from Gradio ImageInput.
        show_confidence: Whether to include confidence scores in display.

    Returns:
        Tuple of (extracted_json_str, confidence_table_md, stats_str).
    """
    from PIL import Image as PILImage

    if image is None:
        return (
            json.dumps({"error": "No image provided."}, indent=2),
            "| Field | Confidence |\n| --- | --- |\n| — | — |",
            "No image provided.",
        )

    try:
        if not isinstance(image, PILImage.Image):
            image = PILImage.fromarray(image).convert("RGB")
        else:
            image = image.convert("RGB")

        engine = _get_engine()
        result = engine.extract(image)

        fields = result.get("fields", {})
        confidence = result.get("confidence", {})
        latency = result.get("latency_ms", 0)
        gpu_mem = result.get("gpu_memory_mb", 0)

        # Clean null values for display
        fields_display = {k: v if v is not None else "N/A" for k, v in fields.items()}
        extracted_json = json.dumps(fields_display, indent=2, ensure_ascii=False)

        # Confidence table (Markdown)
        conf_rows = "\n".join(
            f"| {field:<22} | {'█' * int(score * 10):<10} {score:.2f} |"
            for field, score in confidence.items()
        )
        conf_md = f"| Field | Confidence |\n| --- | --- |\n{conf_rows}"

        stats = (
            f"⏱️ **Latency:** {latency:.1f} ms  |  "
            f"🖥️ **GPU Memory:** {gpu_mem:.1f} MB"
        )

        return extracted_json, conf_md, stats

    except Exception as exc:
        error_msg = f"Extraction failed: {exc}"
        return (
            json.dumps({"error": error_msg}, indent=2),
            "| Field | Confidence |\n| --- | --- |\n| Error | 0.00 |",
            f"❌ {error_msg}",
        )


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------


def build_demo() -> Any:
    """Build and return the Gradio Blocks demo."""
    import gradio as gr

    DESCRIPTION = """
# 📄 DocVision-AI — Document Field Extraction
**Parameter-Efficient Fine-Tuning of Qwen2-VL for Document Understanding**

Upload a receipt, invoice, or financial document to extract structured information using a LoRA fine-tuned Vision-Language Model.

> ⚡ Powered by Qwen2-VL-2B-Instruct + LoRA (PEFT) + BitsAndBytes 4-bit Quantisation
    """

    FIELD_DESCRIPTION = """
Extracted fields:
- 🏪 Merchant Name  
- 📅 Date  
- 🔢 Invoice Number  
- 💰 Total Amount  
- 💵 Tax Amount  
- 🌍 Currency  
- 👤 Customer Name  
- 🪪 ID Number  
    """

    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="indigo",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Inter"),
    )

    with gr.Blocks(theme=theme, title="DocVision-AI") as demo:
        gr.Markdown(DESCRIPTION)

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    type="pil",
                    label="📎 Upload Document Image",
                    height=400,
                )
                show_conf = gr.Checkbox(label="Show Confidence Scores", value=True)
                submit_btn = gr.Button("🔍 Extract Fields", variant="primary", size="lg")

                gr.Markdown(FIELD_DESCRIPTION)

            with gr.Column(scale=1):
                with gr.Tab("📊 Extracted JSON"):
                    json_output = gr.Code(
                        label="Structured Extraction Output",
                        language="json",
                        lines=20,
                    )

                with gr.Tab("📈 Confidence Scores"):
                    confidence_output = gr.Markdown(
                        label="Per-Field Confidence",
                        value="Upload an image to see confidence scores.",
                    )

                stats_output = gr.Markdown(value="")

        # Example images (synthetic)
        example_dir = Path("data/synthetic/images")
        examples = []
        if example_dir.exists():
            example_files = sorted(example_dir.glob("*.png"))[:3]
            examples = [[str(f), True] for f in example_files]

        if examples:
            gr.Examples(
                examples=examples,
                inputs=[image_input, show_conf],
                outputs=[json_output, confidence_output, stats_output],
                fn=extract_from_image,
                cache_examples=False,
                label="📂 Example Documents",
            )

        submit_btn.click(
            fn=extract_from_image,
            inputs=[image_input, show_conf],
            outputs=[json_output, confidence_output, stats_output],
        )

        gr.Markdown(
            """
---
**DocVision-AI** | [GitHub](https://github.com/YOUR_USERNAME/DocVision-AI) | 
Research project demonstrating PEFT fine-tuning for document understanding.
            """
        )

    return demo


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DocVision-AI Gradio Demo")
    parser.add_argument("--host", default="0.0.0.0", help="Server host.")
    parser.add_argument("--port", type=int, default=7860, help="Server port.")
    parser.add_argument("--share", action="store_true", help="Create a public share link.")
    parser.add_argument("--model-config", default="configs/model_config.yaml")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    os.environ["MODEL_CONFIG"] = args.model_config
    if args.checkpoint:
        os.environ["LORA_CHECKPOINT"] = args.checkpoint

    demo = build_demo()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )
