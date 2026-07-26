"""
DocVision-AI: FastAPI REST API
================================
Provides a production-ready REST API for document field extraction.

Endpoints:
  POST /extract           — Extract fields from an uploaded document image
  GET  /health            — Health check
  GET  /fields            — List extractable fields
  GET  /docs              — Auto-generated Swagger UI (FastAPI default)

Each response includes:
  - Extracted field values
  - Per-field confidence scores
  - Inference latency
  - Model metadata
"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from src.utils import EXTRACTION_FIELDS, get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Pydantic Response Models
# ---------------------------------------------------------------------------


class ExtractionResult(BaseModel):
    """Structured response for the /extract endpoint."""

    fields: Dict[str, Optional[str]] = Field(
        description="Extracted document fields with their values."
    )
    confidence: Dict[str, float] = Field(
        description="Per-field confidence scores in [0.0, 1.0]."
    )
    latency_ms: float = Field(description="Inference latency in milliseconds.")
    gpu_memory_mb: float = Field(description="GPU memory used during inference (MB).")
    raw_output: str = Field(description="Raw model output text before JSON parsing.")
    model_id: str = Field(description="Identifier of the model used for inference.")


class HealthResponse(BaseModel):
    """Health check response model."""

    status: str
    model_loaded: bool
    device: str
    timestamp: float


class FieldsResponse(BaseModel):
    """List of extractable fields."""

    fields: List[str]
    count: int


# ---------------------------------------------------------------------------
# App Factory
# ---------------------------------------------------------------------------


def create_app(
    model_config_path: str = "configs/model_config.yaml",
    lora_checkpoint: Optional[str] = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        model_config_path: Path to model configuration YAML.
        lora_checkpoint: Optional LoRA checkpoint directory.

    Returns:
        Configured :class:`FastAPI` application.
    """
    app = FastAPI(
        title="DocVision-AI API",
        description=(
            "REST API for structured field extraction from document images "
            "using a LoRA fine-tuned Vision-Language Model (Qwen2-VL)."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Lazy-loaded inference engine (shared across requests)
    _state: Dict[str, Any] = {
        "engine": None,
        "model_id": "not-loaded",
        "device": "cpu",
        "loaded": False,
    }

    def _get_engine() -> Any:
        if _state["engine"] is None:
            from src.inference import build_inference_engine, get_device

            logger.info("Loading inference engine (first request)...")
            engine = build_inference_engine(model_config_path, lora_checkpoint=lora_checkpoint)
            _state["engine"] = engine
            _state["model_id"] = os.environ.get("MODEL_ID", "Qwen2-VL-2B-Instruct")
            _state["device"] = str(engine.device)
            _state["loaded"] = True
            logger.info("Engine ready on device: %s", _state["device"])
        return _state["engine"]

    # -----------------------------------------------------------------------
    # Routes
    # -----------------------------------------------------------------------

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check() -> HealthResponse:
        """Return API health status and model readiness."""
        return HealthResponse(
            status="healthy",
            model_loaded=_state["loaded"],
            device=_state["device"],
            timestamp=time.time(),
        )

    @app.get("/fields", response_model=FieldsResponse, tags=["System"])
    async def list_fields() -> FieldsResponse:
        """Return the list of extractable document fields."""
        return FieldsResponse(fields=EXTRACTION_FIELDS, count=len(EXTRACTION_FIELDS))

    @app.post(
        "/extract",
        response_model=ExtractionResult,
        tags=["Extraction"],
        summary="Extract structured fields from a document image",
    )
    async def extract_fields(
        file: UploadFile = File(
            ...,
            description="Document image file (JPEG, PNG, TIFF, WebP).",
        ),
    ) -> ExtractionResult:
        """Extract structured JSON fields from an uploaded document image.

        **Input**: A document image (receipt, invoice, bill, or financial document).

        **Output**: Extracted fields with confidence scores and inference metadata.

        **Supported formats**: JPEG, PNG, TIFF, WEBP, BMP.
        """
        # Validate content type
        allowed_types = {
            "image/jpeg", "image/png", "image/tiff", "image/webp", "image/bmp",
        }
        if file.content_type and file.content_type.lower() not in allowed_types:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported media type: {file.content_type}. "
                       f"Supported: {', '.join(allowed_types)}",
            )

        # Read image
        try:
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert("RGB")
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to decode image: {exc}",
            ) from exc

        # Validate image dimensions
        w, h = image.size
        if w < 32 or h < 32:
            raise HTTPException(
                status_code=400,
                detail=f"Image too small: {w}×{h} px. Minimum: 32×32 px.",
            )

        # Run inference
        try:
            engine = _get_engine()
            result = engine.extract(image)
        except Exception as exc:
            logger.error("Inference error: %s", exc)
            raise HTTPException(
                status_code=500,
                detail=f"Inference failed: {exc}",
            ) from exc

        return ExtractionResult(
            fields=result.get("fields", {}),
            confidence=result.get("confidence", {}),
            latency_ms=result.get("latency_ms", 0.0),
            gpu_memory_mb=result.get("gpu_memory_mb", 0.0),
            raw_output=result.get("raw_output", ""),
            model_id=_state["model_id"],
        )

    @app.post(
        "/extract/batch",
        tags=["Extraction"],
        summary="Extract fields from multiple document images",
    )
    async def batch_extract(
        files: List[UploadFile] = File(
            ...,
            description="Multiple document image files.",
        ),
    ) -> Dict[str, Any]:
        """Process multiple document images in a single request.

        Returns a list of extraction results in the same order as the uploaded files.
        """
        if len(files) > 20:
            raise HTTPException(
                status_code=400,
                detail="Maximum 20 files per batch request.",
            )

        results = []
        engine = _get_engine()

        for i, file in enumerate(files):
            try:
                contents = await file.read()
                image = Image.open(io.BytesIO(contents)).convert("RGB")
                result = engine.extract(image)
                results.append({
                    "index": i,
                    "filename": file.filename,
                    "status": "success",
                    **result,
                })
            except Exception as exc:
                logger.warning("Batch item %d failed: %s", i, exc)
                results.append({
                    "index": i,
                    "filename": getattr(file, "filename", f"file_{i}"),
                    "status": "error",
                    "error": str(exc),
                })

        return {
            "total": len(files),
            "successful": sum(1 for r in results if r["status"] == "success"),
            "failed": sum(1 for r in results if r["status"] == "error"),
            "results": results,
        }

    return app


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

# Global app instance for ASGI servers (uvicorn, gunicorn)
app = create_app(
    model_config_path=os.environ.get("MODEL_CONFIG", "configs/model_config.yaml"),
    lora_checkpoint=os.environ.get("LORA_CHECKPOINT", None),
)

if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="DocVision-AI FastAPI Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--model-config", default="configs/model_config.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--reload", action="store_true")
    parsed = parser.parse_args()

    os.environ["MODEL_CONFIG"] = parsed.model_config
    if parsed.checkpoint:
        os.environ["LORA_CHECKPOINT"] = parsed.checkpoint

    uvicorn.run(
        "src.api:app",
        host=parsed.host,
        port=parsed.port,
        workers=parsed.workers,
        reload=parsed.reload,
        log_level="info",
    )
