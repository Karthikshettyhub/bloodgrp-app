# Blood Group Slide Reader (deployment)

Deployment build of the blood-group slide reader: FastAPI + a MobileNetV2 model (ONNX) + the React web app.
Upload a photo of a slide test (4 drops, left to right: anti-A, anti-B, anti-AB, anti-D); it returns each
drop's reading and the ABO/Rh group, or "retest" / "retake" when the reading is not safe.

Trained on ABO-BTI (Daas, Chebli, Hafs 2025, doi:10.5281/zenodo.16971046, CC BY 4.0).

**Educational prototype. Not a medical device. Every result must be confirmed by a laboratory.**

Deploy: Render → New → Blueprint → this repository (uses `render.yaml`, free plan).
API: `POST /api/analyze` (multipart field `image`), `GET /api/health`.
