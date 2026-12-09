# EyeScan AI

AI-assisted screening for **diabetic retinopathy (DR)** from retinal fundus photographs. The system grades an image into five stages (No DR, Mild, Moderate, Severe, Proliferative DR) and shows the probability of each stage in a simple web app.

> \\\*\\\*Hackathon research prototype. Not a clinically validated diagnostic tool.\\\*\\\* Results must not be used for medical decisions.

**Team:** MedTechX · Noura, Nour, Bisan, Saria, Reham, Hala

\---

## How it works

1. A user registers, signs in and uploads a fundus image in the web app.
2. The image is sent to a **FastAPI** backend, which validates it and resizes it to 224 × 224 RGB (pixel values stay in the 0–255 range).
3. A trained **EfficientNetB0** model (TensorFlow / Keras) returns five class probabilities.
4. The web app shows the predicted stage, the model's confidence, all five probabilities and a printable report.

|Part|Technology|
|-|-|
|Model|EfficientNetB0 (ImageNet transfer learning, fine-tuned), TensorFlow 2.21 / Keras 3.13|
|Backend|Python, FastAPI, SQLite (accounts)|
|Frontend|Plain HTML, CSS and JavaScript|
|Dataset|APTOS 2019 Blindness Detection (images are **not** included in this repo)|

## Results

Final model: `EyeScan\\\_AI\\\_Experiment3.keras`, evaluated on a held-out validation set of 701 images.

|Metric|Value|
|-|-|
|Accuracy|0.810|
|Macro F1|0.675|

|Class|Precision|Recall|F1|Images|
|-|-|-|-|-|
|No DR|0.972|0.986|0.979|357|
|Mild|0.495|0.690|0.576|71|
|Moderate|0.781|0.634|0.700|186|
|Severe|0.636|0.525|0.575|40|
|Proliferative DR|0.500|0.596|0.544|47|

How we got there (validation set, same 701 images each time):

|Step|What changed|Accuracy|Macro F1|
|-|-|-|-|
|Baseline|Frozen EfficientNetB0 + new classification head, class weights|0.81|≈ 0.64|
|Fine-tuned V1|Unfroze the last 20 layers, low learning rate|0.786|0.637|
|Experiment 2|Added flip, rotation and zoom augmentation|0.786|0.645|
|**Experiment 3 (final)**|Raised the Moderate class weight, lower learning rate|**0.810**|**0.675**|

The full training and evaluation code is in [`notebook/`](notebook/).

## Repository structure

```
EyeScan-AI/
  backend/    FastAPI server, trained model (models/), setup instructions
  frontend/   Web app (index.html, app.js, config.js, report.js, style.css)
  notebook/   Training and evaluation notebook
```

## Run it locally

You need **Python 3.12** (TensorFlow 2.21 supports Python 3.10–3.13). On Windows, tick "Add python.exe to PATH" when installing.

**1. Start the backend** (first terminal):

```bash
cd backend
pip install -r requirements.txt
python -m uvicorn main:app --port 8000
```

Wait for "Uvicorn running on http://127.0.0.1:8000". Loading the model takes a few seconds. Check http://localhost:8000/health shows `"model\\\_loaded": true`.

**2. Start the frontend** (second terminal):

```bash
cd frontend
python -m http.server 5500
```

**3. Open http://localhost:5500** (use `localhost`, not `127.0.0.1`, so the login cookie works). Register, sign in, and upload a fundus image.

`frontend/config.js` must have `DEMO\\\_MODE = false` for the app to talk to the backend. More detail, including the API and error codes, is in [`backend/README.md`](backend/README.md).

## Limitations

* **Not for clinical use.** The model has not been clinically validated or tested on external datasets.
* **Weaker on the rarer stages.** Mild, Severe and Proliferative DR have far fewer training examples and score around 0.54–0.58 F1.
* **Optimistic estimate.** The same validation set was used to choose the final model and to report its scores, and there is no separate test set, so the numbers are probably a little high.
* **Grad-CAM shows model attention, not diagnoses. The heatmap marks where the model looked. It is not a verified lesion detection, and it is coarse (built from a 7 × 7 grid).**
* **Demo-grade login.** Accounts use salted password hashes, but there is no rate limiting or password reset. Do not upload real patient data.

## Data

Trained on the public [APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection) dataset. The images are not redistributed here; download them from Kaggle under the competition's terms.

