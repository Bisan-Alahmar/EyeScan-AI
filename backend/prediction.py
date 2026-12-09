"""Image validation, preprocessing and prediction for EyeScan AI.

Preprocessing reproduces how the TRAINING images were made. The team's
`processed_images` folder (what the notebook trained on) was verified to be the
original photo resized with Pillow's bicubic filter: on a test image the result
matched the processed file exactly (difference 0.00). So uploads are handled the
same way:

    RGB image  ->  resize((224, 224), BICUBIC)  ->  float32, values 0-255
    ->  add batch dimension  ->  (1, 224, 224, 3)

The notebook's own `preprocess_image` helper resizes with TensorFlow's bilinear
filter instead, which differs by about 1 grey level (out of 255) on a large
image. EfficientNetB0 does its own input preprocessing inside the model, so the
image must NOT be divided by 255 or normalised here.

Research prototype only - not a clinically validated diagnostic tool.
"""
from __future__ import annotations

import io
import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image

logger = logging.getLogger("eyescan.prediction")

IMG_SIZE = 224
CLASS_NAMES: List[str] = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

MAX_UPLOAD_BYTES = 10 * 1024 * 1024   # 10 MB
MAX_PIXELS = 50_000_000               # guards against decompression bombs
MIN_SIDE = 32                         # reject thumbnails / icons
ALLOWED_FORMATS = {"PNG", "JPEG"}     # the model was trained on PNG files


class InvalidImageError(ValueError):
    """The uploaded file is not a usable retinal image. Carries an HTTP status code."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


class PredictionError(RuntimeError):
    """The model ran but produced an unusable result."""


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_image_bytes(data: bytes) -> Tuple[int, int, str]:
    """Check that `data` is a decodable PNG/JPEG of sensible size.

    Returns (width, height, format). Raises InvalidImageError otherwise.
    Pillow is used only for these checks; preprocessing itself uses TensorFlow.
    """
    if not data:
        raise InvalidImageError("The uploaded file is empty.", 400)
    if len(data) > MAX_UPLOAD_BYTES:
        raise InvalidImageError(
            f"File is too large. Maximum size is {MAX_UPLOAD_BYTES // 1_048_576} MB.", 413)

    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = img.format
            width, height = img.size
            if fmt not in ALLOWED_FORMATS:
                raise InvalidImageError(
                    f"Unsupported image format '{fmt}'. Upload a PNG or JPEG image.", 415)
            if width * height > MAX_PIXELS:
                raise InvalidImageError(
                    f"Image is too large ({width}x{height} pixels).", 413)
            if min(width, height) < MIN_SIDE:
                raise InvalidImageError(
                    f"Image is too small ({width}x{height}); minimum side is {MIN_SIDE} px.", 422)
            img.verify()  # detects truncated / corrupted files
    except InvalidImageError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        # UnidentifiedImageError is a subclass of OSError.
        raise InvalidImageError("The file is not a valid or readable image.", 422) from exc

    return width, height, fmt


# --------------------------------------------------------------------------- #
# Preprocessing (identical to the notebook)
# --------------------------------------------------------------------------- #
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Raw PNG/JPEG bytes -> float32 array (1, 224, 224, 3), values kept in 0-255."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            # 16-bit / float images would silently give wrong predictions.
            if img.mode in ("I", "I;16", "I;16L", "I;16B", "F"):
                raise InvalidImageError(
                    "Unsupported pixel depth: expected an 8-bit-per-channel image.", 422)
            rgb = img.convert("RGB")
            resized = rgb.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
            array = np.asarray(resized, dtype=np.float32)    # NO division by 255
    except InvalidImageError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("The image could not be decoded.", 422) from exc
    return array[np.newaxis, ...]


# --------------------------------------------------------------------------- #
# Grad-CAM extension point
# --------------------------------------------------------------------------- #
# Contract for the Explainable-AI module (see gradcam.py):
#     fn(model, batch, class_id, image_bytes) -> Optional[{"overlay": str, "heatmap": str}]
#   model        the loaded Keras model (nested EfficientNetB0 layer: "efficientnetb0")
#   batch        the preprocessed (1, 224, 224, 3) float32 numpy array, values 0-255
#   class_id     predicted class (0-4)
#   image_bytes  the original uploaded file, so the result can match its proportions
#   returns      base64-encoded PNG strings (no "data:" prefix): "overlay" is the photo
#                blended with the heatmap, "heatmap" is a transparent heatmap-only layer
GradCamFn = Callable[[tf.keras.Model, np.ndarray, int, bytes], Optional[Dict[str, str]]]
_gradcam_fn: Optional[GradCamFn] = None


def register_gradcam(fn: Optional[GradCamFn]) -> None:
    """Plug in the Grad-CAM function (call once at start-up). Pass None to disable."""
    global _gradcam_fn
    _gradcam_fn = fn


def generate_gradcam(model: tf.keras.Model, batch: np.ndarray, class_id: int,
                     image_bytes: bytes) -> Optional[Dict[str, str]]:
    """Return the Grad-CAM images, or None if no module is registered or it fails.

    A Grad-CAM failure never blocks the prediction itself.
    """
    if _gradcam_fn is None:
        return None
    try:
        return _gradcam_fn(model, batch, class_id, image_bytes)
    except Exception:  # noqa: BLE001
        logger.exception("Grad-CAM generation failed; returning no heatmap")
        return None


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def predict_image(model: tf.keras.Model, image_bytes: bytes) -> Dict[str, object]:
    """Run the real model on one image and return the structured result."""
    batch = preprocess_image(image_bytes)
    probs = np.asarray(model.predict(batch, verbose=0)[0], dtype=np.float64)

    if probs.shape != (len(CLASS_NAMES),) or not np.all(np.isfinite(probs)):
        raise PredictionError(f"Model returned an invalid output of shape {probs.shape}.")
    if abs(float(probs.sum()) - 1.0) > 1e-3:
        raise PredictionError(
            f"Model output is not a probability distribution (sum={probs.sum():.4f}).")

    class_id = int(np.argmax(probs))
    gradcam = generate_gradcam(model, batch, class_id, image_bytes) or {}
    return {
        "class_id": class_id,
        "class_name": CLASS_NAMES[class_id],
        "confidence": float(probs[class_id]),
        "probabilities": {name: float(p) for name, p in zip(CLASS_NAMES, probs)},
        "gradcam_image": gradcam.get("overlay"),          # base64 PNG or None
        "gradcam_heatmap": gradcam.get("heatmap"),        # base64 PNG or None
    }
