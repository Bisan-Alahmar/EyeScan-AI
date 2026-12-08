# EyeScan AI

Retinal fundus image analysis interface for five-stage diabetic retinopathy classification using EfficientNetB0 and APTOS 2019.

## Local development

Serve the project directory over HTTP:

```bash
python3 -m http.server 5500
```

Open http://localhost:5500. On Windows, use `py -m http.server 5500`.

## Project structure

| File | Responsibility |
|---|---|
| index.html | Application shell and entry point |
| style.css | Layout, components, responsive styles and print layout |
| app.js | Routing, session management, image upload and results rendering |
| config.js | API origin, endpoint paths, upload field and local access configuration |

## API configuration

Set `API_BASE` to the backend origin, update `ENDPOINTS` and `IMAGE_FIELD` to match the server, and set `DEMO_MODE` to `false` when authentication and prediction endpoints are available. Local preview access does not create persistent accounts or execute inference.

The following interface is proposed and must be confirmed against the deployed API.

| Method | Route | Contract |
|---|---|---|
| POST | /auth/register | JSON: name, email, password |
| POST | /auth/login | JSON: email, password; session cookie |
| GET | /auth/me | JSON: name, email; 401 if unauthenticated |
| POST | /auth/logout | Invalidate session; 204 |
| POST | /predict | Multipart image field `file`; prediction JSON |

Example response schema (sample values):

```json
{"predicted_class":2,"probabilities":[0.05,0.10,0.70,0.10,0.05],"gradcam_url":null,"gradcam_heatmap_url":null}
```

Class order: 0 No DR, 1 Mild, 2 Moderate, 3 Severe, 4 Proliferative DR. Probabilities must be finite values between 0 and 1 and sum to approximately 1. The predicted class must match the maximum probability.

## Image pipeline

The browser sends the original JPEG or PNG file (maximum 10 MB). The server validates and decodes the image, converts to RGB, resizes to 224 × 224, and retains pixel values in the 0–255 range without additional division by 255. Match the training pipeline. Server-side validation must also check dimensions and suitability of the fundus image.

`gradcam_url` accepts a composited overlay; `gradcam_heatmap_url` accepts a separate aligned heatmap and enables opacity control. Both accept same-API-origin URLs or PNG/JPEG base64 data URLs. Return null when unavailable.

## Application integration points

| Function | Responsibility |
|---|---|
| api() | Credentialed HTTP requests and response handling |
| route() | Hash routing and workspace access guard |
| auth() | Registration and sign-in forms |
| overview() | Session metrics and recent activity |
| dashboard(), choose() | Image selection, validation and preview |
| predict(), validate() | Multipart inference request and response validation |
| results(), heatmap() | Classification, confidence, probabilities and Grad-CAM |
| historyPage() | Current-session analysis records |
| profile() | Read-only account information |

History is currently in memory; `/history` is reserved for persistent history integration. Profile updates require a separate endpoint. PDF export uses the browser print dialog.

## Deployment

Host the frontend on a static HTTPS server and deploy the Python API and model on a persistent service with sufficient memory, process supervision and health checks. Prefer a shared HTTPS origin. For separate origins configure exact-origin credentialed CORS, secure cookies and CSRF protection. Do not expose API secrets in client code.

Before deployment, verify the actual API contract, authentication, image preprocessing, class ordering and Grad-CAM alignment. Implement server-side authorization, rate limiting, secure storage, retention and privacy controls before processing sensitive data. Clinical validation is outside the scope of this frontend.

## Analysis workflow

Upload → review → processing → results. The prediction request has a 120-second timeout. Failed requests retain the selected image for retry. Successful responses update session history and overview metrics; each history record retains its original image and full response until sign-out. The sample report is available only in local access mode, uses fixed illustrative probabilities, and is excluded from history. It does not execute inference. Registration in local access mode navigates to sign-in without creating an account. Persistent accounts and history require server implementation.

## Report export

`report.js` owns the independent A4 print template and report metadata. `reportMetadata()` assigns a UUID-based identifier, timestamp and account name when a prediction completes. These are client-generated session metadata; a persistent backend should issue authoritative report IDs and timestamps and store them with the analysis record. `renderReport()` receives validated probabilities and approved image URLs; `printReport()` waits for image decoding before opening the browser print dialog. Select Save as PDF, A4, and disable browser headers and footers for the intended layout. The report includes the original image, available Grad-CAM, classification probabilities, model details and medical limitation. A sample report has no original image or heatmap and is explicitly identified as illustrative.
