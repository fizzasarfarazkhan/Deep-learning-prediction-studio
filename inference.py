"""
Reusable image inference module for the CIFAR-10 ResNet18 Prediction Studio.

Responsibilities:
1. Build the exact ResNet18 + Dropout + 10-class linear head architecture used in training.
2. Provide the exact preprocessing transform paired with ResNet18_Weights.DEFAULT.
3. Validate uploaded/selected PIL images before running inference.
4. Load the saved best validation checkpoint safely (map_location="cpu", weights_only=True).
5. Run inference and return top-k predictions, confidence, low-confidence flag, and latency.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from PIL import Image
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_CHECKPOINT_PATH = ARTIFACTS_DIR / "resnet18_cifar10_best.pt"

CLASS_NAMES: list[str] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

MAX_IMAGE_DIMENSION = 2048
LOW_CONFIDENCE_THRESHOLD = 0.50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(
    num_classes: int = len(CLASS_NAMES),
    dropout: float = 0.2,
    weights: ResNet18_Weights | None = None,
) -> nn.Module:
    """Create ResNet18 with a regularized classification head for CIFAR-10."""
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def get_eval_transform():
    """
    Return the deterministic evaluation/inference preprocessing transform.

    Matches ResNet18_Weights.DEFAULT:
    - Resize shortest side to 256 (bilinear)
    - Center crop to 224 x 224
    - Convert to float32 tensor in [0.0, 1.0] with shape [3, 224, 224]
    - Normalize with ImageNet mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    """
    return ResNet18_Weights.DEFAULT.transforms()


def validate_image_upload(image: Any) -> bool:
    """Return True only for a readable PIL Image within documented dimension bounds."""
    return (
        isinstance(image, Image.Image)
        and image.width > 0
        and image.height > 0
        and image.width <= MAX_IMAGE_DIMENSION
        and image.height <= MAX_IMAGE_DIMENSION
    )


def load_model(
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
    device: torch.device = DEVICE,
) -> tuple[nn.Module, Any, list[str], dict[str, Any]]:
    """
    Restore the trained ResNet18 classifier and matching preprocessing transform.

    Returns:
        (model, image_transform, class_names, metadata)
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt_path}'. Run `python train.py` first to train and save the model."
        )

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    class_names = list(checkpoint.get("class_names", CLASS_NAMES))
    dropout = float(checkpoint.get("dropout", 0.2))

    model = build_model(num_classes=len(class_names), dropout=dropout, weights=None)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    model.eval()

    image_transform = get_eval_transform()
    metadata = {
        "checkpoint_path": str(ckpt_path),
        "best_epoch": checkpoint.get("best_epoch"),
        "best_stage": checkpoint.get("best_stage"),
        "best_val_accuracy": checkpoint.get("best_val_accuracy"),
        "best_val_loss": checkpoint.get("best_val_loss"),
        "dropout": dropout,
        "weights_name": checkpoint.get("weights_name", "ResNet18_Weights.DEFAULT"),
        "device": str(device),
    }
    return model, image_transform, class_names, metadata


def predict_image(
    image: Image.Image,
    model: nn.Module,
    image_transform: Any,
    class_names: list[str],
    top_k: int = 3,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """
    Validate, preprocess, and classify a single PIL image.

    Returns a dictionary with:
        - top_class: str
        - top_confidence: float
        - low_confidence: bool (True if top_confidence < 0.50)
        - latency_ms: float
        - predictions: list[dict] with "class_name" and "confidence"
    """
    if not validate_image_upload(image):
        raise ValueError(
            f"Upload a valid image no larger than {MAX_IMAGE_DIMENSION} x {MAX_IMAGE_DIMENSION} pixels."
        )

    target_device = device or next(model.parameters()).device
    k = max(1, min(top_k, len(class_names)))

    start_time = time.perf_counter()
    rgb_image = image.convert("RGB")
    image_tensor = image_transform(rgb_image).unsqueeze(0).to(target_device)

    model.eval()
    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)
        top_probs, top_indices = probabilities.topk(k=k, dim=1)

    latency_ms = (time.perf_counter() - start_time) * 1000.0

    predictions = [
        {
            "class_name": class_names[idx],
            "confidence": float(prob),
        }
        for prob, idx in zip(
            top_probs[0].cpu().tolist(),
            top_indices[0].cpu().tolist(),
        )
    ]

    top_prediction = predictions[0]
    return {
        "top_class": top_prediction["class_name"],
        "top_confidence": top_prediction["confidence"],
        "low_confidence": top_prediction["confidence"] < LOW_CONFIDENCE_THRESHOLD,
        "latency_ms": round(latency_ms, 2),
        "predictions": predictions,
    }


def predict_from_path(
    image_path: Path | str,
    model: nn.Module,
    image_transform: Any,
    class_names: list[str],
    top_k: int = 3,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Load an image file from disk and run `predict_image`."""
    with Image.open(image_path) as img:
        img.load()
        return predict_image(
            image=img,
            model=model,
            image_transform=image_transform,
            class_names=class_names,
            top_k=top_k,
            device=device,
        )
