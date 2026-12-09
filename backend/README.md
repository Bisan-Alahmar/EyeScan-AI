# EyeScan AI – Backend

FastAPI service that serves the trained `EyeScan_AI_Experiment3.keras` model
(EfficientNetB0, 5-class diabetic retinopathy grading).

> **Hackathon research prototype. Not a clinically validated diagnostic tool.**
> Results must not be used for medical decisions.

## Structure

```
backend/
  main.py           FastAPI app, /health and /predict
  auth.py           register / login / logout for the frontend
  gradcam.py        Grad-CAM heatmap
  model_loader.py   loads the model once at start-up, checks its shapes
  prediction.py     image validation, preprocessing, prediction, Grad-CAM hook
  requirements.txt
  README.md
  models/
    EyeScan_AI_Experiment3.keras   <- put the trained model here
```

## Setup

1. Copy the trained model to `backend/models/EyeScan_AI_Experiment3.keras`
   (or point `EYESCAN_MODEL_PATH` at it).
2. Create a virtual environment and install the dependencies. Use a Python
   version supported by TensorFlow 2.21. `requirements.txt` pins
   TensorFlow 2.21.0 (printed by the notebook) and Keras 3.13.2 (recorded in the
   model file's metadata), which are the versions the model was saved with.

   ```bash
   cd backend
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Start the server **from inside `backend/`**:

   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

   Interactive docs: http://localhost:8000/docs

### Environment variables (all optional)

| Variable | Default | Purpose |
|---|---|---|
| `EYESCAN_MODEL_PATH` | `backend/models/EyeScan_AI_Experiment3.keras` | Model location |
| `EYESCAN_CORS_ORIGINS` | `http://localhost:5500,http://127.0.0.1:5500` | Comma-separated allowed browser origins (exact origins; `*` does not work with login cookies) |
| `EYESCAN_DB_PATH` | `backend/users.db` | SQLite file for user accounts |

## API

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_path": ".../backend/models/EyeScan_AI_Experiment3.keras",
  "model_input_shape": [null, 224, 224, 3],
  "model_output_shape": [null, 5],
  "error": null
}
```

If the model failed to load, the server still starts, `status` is `"degraded"`,
`model_loaded` is `false`, `error` explains why, and `/predict` returns `503`.

### `POST /predict`

Multipart form upload, field name `file` (PNG or JPEG, max 10 MB).

```bash
curl -X POST http://localhost:8000/predict -F "file=@fundus.png"
```

```json
{
  "predicted_class": 0,
  "confidence": 0.97,
  "probabilities": [0.97, 0.02, 0.003, 0.00001, 0.0002],
  "gradcam_url": null,
  "gradcam_heatmap_url": null,
  "class_id": 0,
  "class_name": "No DR",
  "probabilities_by_class": {
    "No DR": 0.97,
    "Mild": 0.02,
    "Moderate": 0.003,
    "Severe": 0.00001,
    "Proliferative DR": 0.0002
  },
  "gradcam_image": null,
  "disclaimer": "Hackathon research prototype. ..."
}
```

(Numbers above are illustrative of the format only.)

`predicted_class`, `confidence`, `probabilities` (a list of 5 in class order),
`gradcam_url` and `gradcam_heatmap_url` are what the EyeScan frontend reads.
`class_name`, `probabilities_by_class` and `gradcam_image` are readable extras.
`gradcam_url` is `data:image/png;base64,<gradcam_image>` (see the Grad-CAM section).

### Account routes (used by the frontend)

| Method | Route | Body / result |
|---|---|---|
| POST | `/auth/register` | JSON `name`, `email`, `password` (min 8 chars) → 201; 409 if the email exists |
| POST | `/auth/login` | JSON `email`, `password` → sets an HttpOnly session cookie; 401 if wrong |
| GET | `/auth/me` | `{name, email}`; 401 if not signed in |
| POST | `/auth/logout` | 204 |

Accounts are stored in `users.db` (SQLite, salted PBKDF2 hashes). Sessions are kept
in memory, so a server restart signs everyone out. This is demo-grade login: no rate
limiting, no password reset, and the cookie is not HTTPS-only. `/predict` itself does
not require login, so the `/docs` test page still works. Do not put real patient
images through this prototype.

## Connecting the frontend

1. Start this backend: `python -m uvicorn main:app --port 8000`
2. In the frontend's `config.js` set `export const DEMO_MODE = false;` (and keep
   `API_BASE = 'http://localhost:8000'`).
3. Serve the frontend from its folder: `python -m http.server 5500`
4. Open **http://localhost:5500** (use `localhost`, not `127.0.0.1`, so the login
   cookie works). Register, sign in, upload a fundus image.

Class mapping: `0` No DR, `1` Mild, `2` Moderate, `3` Severe, `4` Proliferative DR.

### Errors

All errors use `{"detail": {"error": "<code>", "message": "<text>"}}`.

| Status | `error` | Cause |
|---|---|---|
| 400 | `invalid_image` | Empty file |
| 413 | `invalid_image` | File over 10 MB or over 50 megapixels |
| 415 | `invalid_image` | Not PNG/JPEG |
| 422 | `invalid_image` | Corrupt/undecodable, smaller than 32 px, not 8-bit; or `file` field missing |
| 500 | `prediction_failed` / `internal_error` | Model output unusable / unexpected failure |
| 503 | `model_not_loaded` | Model missing or incompatible (see `/health`) |

## Preprocessing (verified against the training images)

The model was trained on the team's `processed_images` (224 × 224 PNGs). Comparing one
of them with its original photo showed it is a plain **Pillow bicubic resize**: the
result matched the processed file exactly (difference 0.00 on the 0–255 scale). The
backend therefore does the same to every upload:

1. Open the image and convert it to **RGB**
2. `resize((224, 224), BICUBIC)` with Pillow
3. Convert to `float32` – values stay **0–255**, no division by 255
4. Add a batch dimension → shape `(1, 224, 224, 3)`

No cropping, contrast enhancement or other fundus-specific processing is applied,
because the processed training images have none (the black borders are kept and the
image is squashed to a square). 16-bit images are rejected. The training data was
PNG; JPEG uploads are accepted but their compression artefacts were not part of
training.

Note: the notebook's own `preprocess_image` helper resizes with TensorFlow's bilinear
filter, which differs from the training images by about 1 grey level (out of 255) on a
large photo. This backend follows the training images instead.

## Verifying the model end to end

Run a real fundus image through the API and check the probabilities:

```bash
curl -s -X POST http://localhost:8000/predict -F "file=@fundus.png" \
 | python -c "import sys,json; r=json.load(sys.stdin); p=r['probabilities']; print(r['class_name'], len(p), 'probabilities, sum =', round(sum(p.values()),6))"
```

Expected: `5 probabilities, sum = 1.0`.

Parity check with the notebook: the notebook's sanity cell classified the first
row of `val_data.csv` as `No DR` with probabilities
`No DR 0.97393, Mild 0.02259, Moderate 0.003285, Severe 1.5e-05, Proliferative DR 1.75e-04`.
Sending that same image to `/predict` should reproduce these to about 3 decimals.

## Grad-CAM (heatmap)

`gradcam.py` builds the heatmap with the method from the team notebook: the last
convolution layer of the nested EfficientNetB0 (`top_conv`) is weighted by the gradient
of the predicted class, and only the positive part is kept. It needs no extra libraries
(no OpenCV). `main.py` switches it on at start-up with `register_gradcam(make_gradcam)`.

For every `/predict` the response now carries, drawn at the uploaded photo's own
proportions (longest side 640 px):

| Field | Content |
|---|---|
| `gradcam_url` | data-URL PNG: the photo blended with the colour map |
| `gradcam_heatmap_url` | data-URL PNG: transparent colour map only (the app layers it over the photo with an opacity slider) |
| `gradcam_image` | the same overlay as plain base64 (no `data:` prefix) |

If Grad-CAM fails for any reason, the error is logged in the server window and the three
fields are `null`; the prediction itself is still returned. Grad-CAM shows where the
model paid attention, not verified lesions.

To replace the method, register your own function with `register_gradcam`; its contract
is described at the top of the Grad-CAM section in `prediction.py`.
