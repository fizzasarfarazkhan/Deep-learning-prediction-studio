"""
Optional Stretch Goal · FastAPI Inference Service
=================================================
Run:
    uvicorn api:app --reload

Endpoints:
    GET  /health   -> Service & checkpoint readiness check
    POST /predict  -> Upload a PNG/JPEG image and receive top-3 CIFAR-10 predictions
"""
from __future__ import annotations

from functools import lru_cache
import io

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from inference import CLASS_NAMES, load_model, predict_image

app = FastAPI(
    title="CIFAR-10 ResNet18 Prediction API",
    description="Reusable transfer-learning inference endpoint powered by inference.py.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_cached_model():
    return load_model()


@app.get("/health")
def health_check():
    """Verify API health and whether the trained checkpoint is ready."""
    try:
        _, _, class_names, metadata = get_cached_model()
        return {
            "status": "ok",
            "checkpoint_loaded": True,
            "num_classes": len(class_names),
            "classes": class_names,
            "metadata": metadata,
        }
    except FileNotFoundError as error:
        return {
            "status": "degraded",
            "checkpoint_loaded": False,
            "classes": CLASS_NAMES,
            "detail": str(error),
        }


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...), top_k: int = 3):
    """Classify an uploaded PNG or JPEG image using the saved ResNet18 checkpoint."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as verify_img:
            verify_img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            image = opened.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid PNG or JPEG image.",
        ) from error

    try:
        model, image_transform, class_names, _ = get_cached_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    try:
        result = predict_image(
            image=image,
            model=model,
            image_transform=image_transform,
            class_names=class_names,
            top_k=top_k,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "filename": file.filename,
        **result,
    }
