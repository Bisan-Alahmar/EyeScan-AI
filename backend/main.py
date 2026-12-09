"""EyeScan AI - FastAPI backend.

Run from inside the backend/ folder:
    uvicorn main:app --host 0.0.0.0 --port 8000

Research prototype only - not a clinically validated diagnostic tool.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from auth import init_db, router as auth_router
from model_loader import ModelLoadError, model_store
from prediction import (
    MAX_UPLOAD_BYTES,
    InvalidImageError,
    PredictionError,
    predict_image,
    register_gradcam,
    validate_image_bytes,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("eyescan.main")

# Switch on the Grad-CAM heatmap. If gradcam.py is missing or broken the server still
# starts and /predict simply returns no heatmap.
try:
    from gradcam import make_gradcam
    register_gradcam(make_gradcam)
except Exception:  # noqa: BLE001
    logger.exception("Grad-CAM module could not be loaded; heatmaps are disabled.")

DISCLAIMER = (
    "Hackathon research prototype. Not a clinically validated diagnostic tool; "
    "results must not be used for medical decisions."
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the model once at start-up. A failure is recorded and shown by /health."""
    init_db()
    try:
        model_store.load()
    except ModelLoadError:
        logger.error("Server is starting WITHOUT a model; /predict will return 503.")
    yield


app = FastAPI(
    title="EyeScan AI Backend",
    description="Diabetic retinopathy screening prototype (research use only).",
    version="0.1.0",
    lifespan=lifespan,
)

# The frontend sends its login cookie, so browsers require exact origins here
# (a "*" wildcard is rejected when credentials are included). Open the frontend at
# http://localhost:5500, not 127.0.0.1, so the cookie is treated as same-site.
# Override with a comma-separated list in EYESCAN_CORS_ORIGINS.
_origins = [
    o.strip()
    for o in os.environ.get(
        "EYESCAN_CORS_ORIGINS", "http://localhost:5500,http://127.0.0.1:5500"
    ).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.include_router(auth_router)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class HealthResponse(BaseModel):
    status: str                      # "ok" or "degraded"
    model_loaded: bool
    model_path: Optional[str] = None
    model_input_shape: Optional[list] = None
    model_output_shape: Optional[list] = None
    error: Optional[str] = None


class PredictionResponse(BaseModel):
    # Fields the EyeScan frontend reads
    predicted_class: int
    confidence: float
    probabilities: List[float]            # 5 values in class order 0-4, sum ~ 1
    gradcam_url: Optional[str] = None     # data:image/png;base64,... photo + heatmap blended
    gradcam_heatmap_url: Optional[str] = None   # data URL of the transparent heatmap layer
    # Extra readable fields
    class_id: int
    class_name: str
    probabilities_by_class: Dict[str, float]
    gradcam_image: Optional[str] = None   # raw base64 PNG of the overlay, null if unavailable
    disclaimer: str = DISCLAIMER


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"error": code, "message": message})


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Server is up (this responded) and whether the model is loaded."""
    model = model_store.model
    return HealthResponse(
        status="ok" if model_store.loaded else "degraded",
        model_loaded=model_store.loaded,
        model_path=str(model_store.path) if model_store.path else None,
        model_input_shape=list(model.input_shape) if model else None,
        model_output_shape=list(model.output_shape) if model else None,
        error=model_store.error,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(file: UploadFile = File(..., description="Retinal fundus image (PNG or JPEG)")):
    """Classify one retinal fundus image with the trained model."""
    if not model_store.loaded:
        raise _error(503, "model_not_loaded",
                     model_store.error or "The model is not loaded. Check /health.")

    # Read at most MAX_UPLOAD_BYTES + 1 so oversized uploads are rejected without
    # pulling the whole file into memory.
    data = file.file.read(MAX_UPLOAD_BYTES + 1)

    try:
        validate_image_bytes(data)
        with model_store.lock:
            result = predict_image(model_store.model, data)
    except InvalidImageError as exc:
        raise _error(exc.status_code, "invalid_image", str(exc)) from exc
    except PredictionError as exc:
        logger.error("Prediction error: %s", exc)
        raise _error(500, "prediction_failed", str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error during prediction")
        raise _error(500, "internal_error", "Unexpected error while running the model.") from exc

    gradcam = result["gradcam_image"]
    heatmap = result["gradcam_heatmap"]
    return PredictionResponse(
        predicted_class=result["class_id"],
        confidence=result["confidence"],
        probabilities=list(result["probabilities"].values()),  # dict is in class order
        gradcam_url=f"data:image/png;base64,{gradcam}" if gradcam else None,
        gradcam_heatmap_url=f"data:image/png;base64,{heatmap}" if heatmap else None,
        class_id=result["class_id"],
        class_name=result["class_name"],
        probabilities_by_class=result["probabilities"],
        gradcam_image=gradcam,
    )
