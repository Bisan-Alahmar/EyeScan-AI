"""Model loading for EyeScan AI.

The trained Keras model is loaded ONCE at application start-up and then reused
for every request. Nothing in this file trains, replaces or modifies the model.

Research prototype only - not a clinically validated diagnostic tool.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf

logger = logging.getLogger("eyescan.model_loader")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "EyeScan_AI_Experiment3.keras"

IMG_SIZE = 224
NUM_CLASSES = 5
EXPECTED_INPUT_SHAPE = (None, IMG_SIZE, IMG_SIZE, 3)
EXPECTED_OUTPUT_SHAPE = (None, NUM_CLASSES)


class ModelLoadError(RuntimeError):
    """Raised when the model file is missing, unreadable or incompatible."""


class ModelStore:
    """Holds the single model instance and its load status (used by /health)."""

    def __init__(self) -> None:
        self.model: Optional[tf.keras.Model] = None
        self.path: Optional[Path] = None
        self.error: Optional[str] = None
        # Keras predict() is not guaranteed to be thread-safe, and FastAPI runs
        # sync endpoints in a thread pool, so inference is serialised with this lock.
        self.lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self, path: Optional[os.PathLike | str] = None) -> tf.keras.Model:
        """Load the model from disk. Records the outcome and re-raises on failure."""
        model_path = Path(path or os.environ.get("EYESCAN_MODEL_PATH", DEFAULT_MODEL_PATH))
        self.path = model_path
        self.model = None
        self.error = None

        try:
            model = self._load_and_check(model_path)
        except ModelLoadError as exc:
            self.error = str(exc)
            logger.error("Model loading failed: %s", exc)
            raise

        self.model = model
        logger.info("Model loaded from %s (input %s, output %s)",
                    model_path, model.input_shape, model.output_shape)
        return model

    @staticmethod
    def _load_and_check(model_path: Path) -> tf.keras.Model:
        if not model_path.is_file():
            raise ModelLoadError(
                f"Model file not found at '{model_path}'. Place EyeScan_AI_Experiment3.keras "
                f"in backend/models/ or set the EYESCAN_MODEL_PATH environment variable."
            )

        try:
            # compile=False: inference only; the optimizer state is not needed.
            model = tf.keras.models.load_model(model_path, compile=False)
        except Exception as exc:  # noqa: BLE001 - Keras raises many different types
            raise ModelLoadError(
                f"Could not load '{model_path.name}': {exc}. This model was saved with "
                f"Keras 3.13.2 (TensorFlow 2.21.0 in the notebook); install the same versions."
            ) from exc

        input_shape = tuple(model.input_shape)
        output_shape = tuple(model.output_shape)
        if input_shape != EXPECTED_INPUT_SHAPE:
            raise ModelLoadError(
                f"Unexpected model input shape {input_shape}; expected {EXPECTED_INPUT_SHAPE}."
            )
        if output_shape != EXPECTED_OUTPUT_SHAPE:
            raise ModelLoadError(
                f"Unexpected model output shape {output_shape}; expected {EXPECTED_OUTPUT_SHAPE}."
            )

        # Warm-up: one forward pass on a blank image so the first real request is
        # not slow. The output is discarded and never returned to any client.
        model.predict(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32), verbose=0)
        return model


# Single shared instance, imported by main.py.
model_store = ModelStore()
