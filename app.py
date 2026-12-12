"""FastAPI web application for classifying MNIST and Google Images digit URLs."""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import keras
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from preprocess import (
    ImageFetchError,
    PreprocessedDigit,
    preprocess_from_base64,
    preprocess_from_url,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(
    os.environ.get("MNIST_MODEL_PATH", BASE_DIR / "mnist_trained_model.keras")
)
STATIC_DIR = BASE_DIR / "static"

_state: dict[str, Any] = {
    "model": None,
    "metadata": {},
    "is_sigmoid": False,
}


def _strip_unsupported_keys(
    obj: Any, keys: tuple[str, ...] = ("input_axes", "output_axes")
) -> Any:
    """Remove newer Keras initializer keys when loading models saved in Colab."""
    if isinstance(obj, dict):
        return {
            k: _strip_unsupported_keys(v, keys) for k, v in obj.items() if k not in keys
        }
    if isinstance(obj, list):
        return [_strip_unsupported_keys(v, keys) for v in obj]
    return obj


def _load_keras_compat(model_path: Path) -> keras.Model:
    """Load a .keras archive, falling back to sanitized config deserialization."""
    try:
        return keras.models.load_model(model_path, compile=False)
    except (TypeError, ValueError) as first_err:
        if not zipfile.is_zipfile(model_path):
            raise first_err
        with zipfile.ZipFile(model_path, "r") as zf:
            config = _strip_unsupported_keys(json.loads(zf.read("config.json")))
            model = keras.saving.deserialize_keras_object(config)
            with tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False) as tmp:
                tmp.write(zf.read("model.weights.h5"))
                weights_path = tmp.name
            try:
                model.load_weights(weights_path)
            finally:
                os.unlink(weights_path)
            return model


def _is_sigmoid_output(model: keras.Model) -> bool:
    """Detect whether the model's final layer uses sigmoid rather than softmax."""
    last_layer = model.layers[-1] if model.layers else None
    activation = getattr(last_layer, "activation", None)
    return getattr(activation, "__name__", "") == "sigmoid"


def load_artifacts() -> None:
    """Load the saved Keras model without running any training."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model file not found at {MODEL_PATH}.")
    model = _load_keras_compat(MODEL_PATH)
    _state["model"] = model
    _state["is_sigmoid"] = _is_sigmoid_output(model)
    _state["metadata"] = {
        "model_file": MODEL_PATH.name,
        "input_shape": str(model.input_shape),
        "output_activation": "sigmoid" if _state["is_sigmoid"] else "softmax",
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()
    yield
    _state["model"] = None


app = FastAPI(
    title="MNIST Digit Classifier",
    description="Classify handwritten digits from Google Images URLs, uploads, or canvas drawings.",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class UrlPredictRequest(BaseModel):
    url: str = Field(..., min_length=1, description="Image URL or Google Images URL")


class Base64PredictRequest(BaseModel):
    image: str = Field(..., min_length=1, description="Base64 image or data URL")


class PredictionResponse(BaseModel):
    digit: int
    confidence: float
    probabilities: list[float]
    resolved_url: str | None
    source_preview: str
    processed_preview: str


def _to_calibrated_probabilities(raw: np.ndarray, is_sigmoid: bool) -> list[float]:
    """Convert raw model outputs into calibrated 10-class probabilities summing to 1."""
    if is_sigmoid or abs(float(np.sum(raw)) - 1.0) > 1e-3:
        clipped = np.clip(raw, 1e-7, 1.0 - 1e-7)
        logits = np.log(clipped / (1.0 - clipped))
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
    else:
        probs = raw
    return [round(float(p), 6) for p in probs]


def _run_prediction(item: PreprocessedDigit) -> PredictionResponse:
    model = _state.get("model")
    if model is None:
        load_artifacts()
        model = _state["model"]

    tensor = item.tensor
    if len(model.input_shape) == 3 and tensor.ndim == 4:
        tensor = tensor[..., 0]

    raw_preds = np.asarray(model.predict(tensor, verbose=0)[0], dtype=np.float64)
    digit = int(np.argmax(raw_preds))
    probs = _to_calibrated_probabilities(raw_preds, _state.get("is_sigmoid", False))
    confidence = float(probs[digit])
    return PredictionResponse(
        digit=digit,
        confidence=confidence,
        probabilities=probs,
        resolved_url=item.resolved_url,
        source_preview=item.source_data_url,
        processed_preview=item.processed_data_url,
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the web application frontend."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service and model readiness."""
    return {
        "status": "ok",
        "model_loaded": _state.get("model") is not None,
        "metadata": _state.get("metadata", {}),
    }


@app.post("/api/predict/url", response_model=PredictionResponse)
def predict_from_url(payload: UrlPredictRequest) -> PredictionResponse:
    """Fetch a digit image from a URL (including Google Images links) and classify it."""
    try:
        processed = preprocess_from_url(payload.url)
    except ImageFetchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _run_prediction(processed)


@app.post("/api/predict/base64", response_model=PredictionResponse)
def predict_from_base64(payload: Base64PredictRequest) -> PredictionResponse:
    """Classify an uploaded or canvas-drawn digit image."""
    try:
        processed = preprocess_from_base64(payload.image)
    except ImageFetchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _run_prediction(processed)
