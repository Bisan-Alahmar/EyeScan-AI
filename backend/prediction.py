"""Image validation, preprocessing and prediction for EyeScan AI.

Preprocessing is copied from the team notebook (section 6, `preprocess_image`):

    tf.io.decode_image(bytes, channels=3, expand_animations=False)
    tf.image.resize(image, [224, 224])      # default bilinear, same as training
    tf.cast(image, tf.float32)              # values stay in 0-255, NO division by 255
    tf.expand_dims(image, axis=0)           # (1, 224, 224, 3)

EfficientNetB0 does its own input preprocessing inside the model, so the image
must not be rescaled or normalised here.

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
def preprocess_image(image_bytes: bytes) -> tf.Tensor:
    """Raw PNG/JPEG bytes -> float32 tensor (1, 224, 224, 3), values kept in 0-255."""
    try:
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    except tf.errors.InvalidArgumentError as exc:
        raise InvalidImageError("The image could not be decoded.", 422) from exc

    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])   # same resize as training
    image = tf.cast(image, tf.float32)                      # NO division by 255
    batch = tf.expand_dims(image, axis=0)

    # Safety net, not a transformation: 8-bit images land in 0-255. Something
    # else (e.g. a 16-bit PNG) would silently give wrong predictions.
    low, high = float(tf.reduce_min(batch)), float(tf.reduce_max(batch))
    if low < 0.0 or high > 255.0 + 1e-3:
        raise InvalidImageError(
            "Unsupported pixel depth: expected an 8-bit-per-channel image.", 422)
    return batch


# --------------------------------------------------------------------------- #
# Grad-CAM extension point
# --------------------------------------------------------------------------- #
# Contract for the future Explainable-AI module:
#     fn(model, batch, class_id) -> Optional[str]
#   model     the loaded Keras model (nested EfficientNetB0 layer: "efficientnetb0")
#   batch     the preprocessed (1, 224, 224, 3) float32 tensor, values 0-255
#   class_id  predicted class (0-4)
#   returns   a base64-encoded PNG string (no "data:" prefix), or None
GradCamFn = Callable[[tf.keras.Model, tf.Tensor, int], Optional[str]]
_gradcam_fn: Optional[GradCamFn] = None


def register_gradcam(fn: Optional[GradCamFn]) -> None:
    """Plug in the Grad-CAM function (call once at start-up). Pass None to disable."""
    global _gradcam_fn
    _gradcam_fn = fn


def generate_gradcam(model: tf.keras.Model, batch: tf.Tensor, class_id: int) -> Optional[str]:
    """Return the Grad-CAM image, or None if no module is registered or it fails.

    A Grad-CAM failure never blocks the prediction itself.
    """
    if _gradcam_fn is None:
        return None
    try:
        return _gradcam_fn(model, batch, class_id)
    except Exception:  # noqa: BLE001
        logger.exception("Grad-CAM generation failed; returning gradcam_image=null")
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
    return {
        "class_id": class_id,
        "class_name": CLASS_NAMES[class_id],
        "confidence": float(probs[class_id]),
        "probabilities": {name: float(p) for name, p in zip(CLASS_NAMES, probs)},
        "gradcam_image": generate_gradcam(model, batch, class_id),
    }
