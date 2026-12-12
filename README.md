# MNIST Digit Classifier Web App

Web application serving your pre-trained Keras model ([mnist_trained_model.keras](file:///home/rgukt123/mnist-classifier/mnist_trained_model.keras)) with dedicated preprocessing for real-world digit image URLs from Google Images, uploaded image files, and live canvas drawings.

## Features

- **Uses Pre-Trained Model Directly (`mnist_trained_model.keras`)**
  - Loads your saved `.keras` model at startup with zero training required (and handles Keras Colab initializer config compatibility automatically).
- **Google Images & Direct Image URL Support (`POST /api/predict/url`)**
  - Accepts direct image URLs (`.png`, `.jpg`, `.webp`, `encrypted-tbn0.gstatic.com/...`), `data:image/...;base64,...` thumbnails, and `google.com/imgres?imgurl=...` links.
  - Sends browser-compatible HTTP headers and validates content types.
- **MNIST-Compatible Normalization (`preprocess.py`)**
  - Alpha-composites transparent PNGs onto a contrasting background.
  - Automatically detects light backgrounds (e.g., black ink on white paper) and inverts them to MNIST white-on-black polarity.
  - Segments the digit via Otsu thresholding, crops to the tight bounding box, scales to fit inside 20×20 while preserving aspect ratio, and centers by center of mass on a 28×28 canvas.
- **Interactive Web UI (`/`)**
  - Paste an image URL, drop/upload an image file, or draw a digit directly on the canvas.
  - Inspect the raw input alongside the exact 28×28 normalized image fed to the model, plus calibrated confidence scores for digits `0–9`.

## Run Locally

```bash
~/venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000` in your browser.

## Deploy on Render (via GitHub)

This repository includes [render.yaml](file:///home/rgukt123/mnist-classifier/render.yaml) and CPU-only `tensorflow-cpu` in [requirements.txt](file:///home/rgukt123/mnist-classifier/requirements.txt).

1. Push your changes to GitHub (`main`).
2. On [Render](https://dashboard.render.com), choose **New +** → **Web Service** (or **Blueprint** to auto-read `render.yaml`) and connect `kumar0205/MNIST-CLASSIFIER`.
3. If configuring manually:
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path**: `/health`
