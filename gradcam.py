"""Grad-CAM for EyeScan AI: which parts of the retina the model looked at.

The method is the team's notebook version (cell "make_gradcam_heatmap"): take the last
convolution layer of the nested EfficientNetB0 ("top_conv"), run the rest of the network
by hand so the gradient of the predicted class can be measured, weight the feature maps
by those gradients, and keep the positive part.

Differences from the notebook, for use in the web backend:
- works on the numpy batch produced by prediction.preprocess_image
- no OpenCV: the JET colour map is computed with numpy and images are made with Pillow
- output is drawn at the ORIGINAL photo's aspect ratio (the model sees a squashed
  224 x 224 copy), so it lines up with the photo shown in the web app

Returns two base64 PNGs (no "data:" prefix):
    overlay  original photo blended with the colour map (the notebook's look)
    heatmap  transparent PNG, colour map only, for the frontend's opacity slider

Research prototype only: Grad-CAM shows model attention, not verified lesions.
"""
from __future__ import annotations

import base64
import io
import logging
from typing import Dict, Optional, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image

logger = logging.getLogger("eyescan.gradcam")

BASE_LAYER_NAME = "efficientnetb0"   # the nested backbone inside the saved model
LAST_CONV_NAME = "top_conv"          # last convolution of EfficientNetB0
MAX_OUTPUT_SIDE = 640                # longest side of the returned images, in pixels
OVERLAY_STRENGTH = 0.4               # colour-map share of the overlay (notebook: 0.4)
ALPHA_FLOOR = 0.15                   # attention below this is fully transparent

# Built once per loaded model: (nested backbone, model that stops at LAST_CONV_NAME)
_cache: Dict[int, Tuple[tf.keras.Model, tf.keras.Model]] = {}


def _get_extractor(model: tf.keras.Model) -> Tuple[tf.keras.Model, tf.keras.Model]:
    key = id(model)
    if key not in _cache:
        base = model.get_layer(BASE_LAYER_NAME)
        try:
            conv = base.get_layer(LAST_CONV_NAME)
        except ValueError as exc:
            raise RuntimeError(
                f"Layer '{LAST_CONV_NAME}' not found in '{BASE_LAYER_NAME}'.") from exc
        _cache.clear()   # only one model is ever loaded
        _cache[key] = (base, tf.keras.Model(inputs=base.input, outputs=conv.output))
    return _cache[key]


def compute_heatmap(model: tf.keras.Model, batch: np.ndarray, class_id: int) -> np.ndarray:
    """Return a small (7 x 7) attention map for `class_id`, scaled to 0-1."""
    base, extractor = _get_extractor(model)
    x = tf.convert_to_tensor(batch, dtype=tf.float32)
    skip = (tf.keras.layers.InputLayer, tf.keras.layers.Dropout)

    with tf.GradientTape() as tape:
        conv_out = extractor(x)
        tape.watch(conv_out)

        # Finish the backbone after its last convolution (top_bn, top_activation) ...
        h, after = conv_out, False
        for layer in base.layers:
            if layer.name == LAST_CONV_NAME:
                after = True
                continue
            if after and not isinstance(layer, skip):
                h = layer(h)

        # ... then the classification head (pooling, dense softmax). Dropout is skipped:
        # it does nothing at prediction time.
        preds, after = h, False
        for layer in model.layers:
            if layer.name == BASE_LAYER_NAME:
                after = True
                continue
            if after and not isinstance(layer, skip):
                preds = layer(preds)

        score = preds[:, class_id]

    grads = tape.gradient(score, conv_out)
    if grads is None:
        raise RuntimeError("No gradient reached the last convolution layer.")

    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.tensordot(conv_out[0], weights, axes=[[2], [0]])).numpy()
    peak = float(cam.max())
    return cam / peak if peak > 0 else np.zeros_like(cam)


def _jet(values: np.ndarray) -> np.ndarray:
    """JET colour map (blue -> cyan -> yellow -> red) for values 0-1, as RGB 0-255."""
    r = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1) * 255.0


def _png_base64(array: np.ndarray) -> str:
    image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def render_images(image_bytes: bytes, cam: np.ndarray) -> Dict[str, str]:
    """Draw the attention map on the original photo's proportions."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        original = img.convert("RGB")
    original.thumbnail((MAX_OUTPUT_SIDE, MAX_OUTPUT_SIDE), Image.Resampling.LANCZOS)
    width, height = original.size

    cam_gray = Image.fromarray((np.clip(cam, 0.0, 1.0) * 255).astype(np.uint8))
    smooth = np.asarray(cam_gray.resize((width, height), Image.Resampling.BICUBIC),
                        dtype=np.float32) / 255.0
    colours = _jet(smooth)

    photo = np.asarray(original, dtype=np.float32)
    overlay = (1.0 - OVERLAY_STRENGTH) * photo + OVERLAY_STRENGTH * colours

    alpha = np.clip((smooth - ALPHA_FLOOR) / (1.0 - ALPHA_FLOOR), 0.0, 1.0) * 255.0
    heatmap = np.dstack([colours, alpha])

    return {"overlay": _png_base64(overlay), "heatmap": _png_base64(heatmap)}


def make_gradcam(model: tf.keras.Model, batch: np.ndarray, class_id: int,
                 image_bytes: bytes) -> Optional[Dict[str, str]]:
    """Function registered with prediction.register_gradcam."""
    cam = compute_heatmap(model, batch, class_id)
    return render_images(image_bytes, cam)
