"""
Inference Contract Tests for Deep Learning Prediction Studio
============================================================
Run:
    python -m pytest -q

These tests verify input validation, sample image compatibility, and the
predict_image output contract without requiring a downloaded checkpoint.
"""
from __future__ import annotations

from pathlib import Path
import sys

from PIL import Image
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference import (
    CLASS_NAMES,
    MAX_IMAGE_DIMENSION,
    build_model,
    get_eval_transform,
    predict_image,
    validate_image_upload,
)


def test_image_validation_accepts_rgb_image():
    """A normal RGB image should pass validation."""
    image = Image.new("RGB", (32, 32))
    assert validate_image_upload(image)


def test_image_validation_accepts_grayscale_and_rgba_images():
    """Grayscale ('L') and RGBA images should pass validation (converted to RGB before inference)."""
    gray = Image.new("L", (64, 64))
    rgba = Image.new("RGBA", (64, 64))
    assert validate_image_upload(gray)
    assert validate_image_upload(rgba)


def test_image_validation_rejects_non_image_values():
    """None, strings, and numbers must not be treated as images."""
    assert not validate_image_upload(None)
    assert not validate_image_upload("not an image")
    assert not validate_image_upload(12345)


def test_image_validation_rejects_oversized_images():
    """Images exceeding the 2048-pixel dimension limit must be rejected."""
    too_wide = Image.new("RGB", (MAX_IMAGE_DIMENSION + 1, 10))
    too_tall = Image.new("RGB", (10, MAX_IMAGE_DIMENSION + 1))
    assert not validate_image_upload(too_wide)
    assert not validate_image_upload(too_tall)


def test_bundled_sample_images_pass_validation():
    """Every bundled PNG in sample_images/ must load and pass validate_image_upload()."""
    sample_dir = PROJECT_ROOT / "sample_images"
    sample_files = sorted(sample_dir.glob("*.png"))
    assert len(sample_files) >= 5, "Expected at least 5 bundled sample PNGs."

    for sample_path in sample_files:
        with Image.open(sample_path) as img:
            img.load()
            assert validate_image_upload(img), f"Sample image failed validation: {sample_path.name}"


def test_predict_image_output_contract_without_checkpoint():
    """
    Verify predict_image returns valid keys, sorted probabilities, and handles
    grayscale inputs cleanly using an untrained ResNet18 instance.
    """
    torch.manual_seed(0)
    model = build_model(num_classes=len(CLASS_NAMES), dropout=0.2, weights=None)
    transform = get_eval_transform()

    gray_image = Image.new("L", (32, 32), color=128)
    result = predict_image(
        image=gray_image,
        model=model,
        image_transform=transform,
        class_names=CLASS_NAMES,
        top_k=3,
        device=torch.device("cpu"),
    )

    assert result["top_class"] in CLASS_NAMES
    assert 0.0 <= result["top_confidence"] <= 1.0
    assert isinstance(result["low_confidence"], bool)
    assert result["latency_ms"] >= 0.0
    assert len(result["predictions"]) == 3

    confidences = [item["confidence"] for item in result["predictions"]]
    assert confidences == sorted(confidences, reverse=True)
    assert sum(confidences) <= 1.0001
    for item in result["predictions"]:
        assert item["class_name"] in CLASS_NAMES


def test_predict_image_rejects_invalid_input():
    """predict_image should raise ValueError when given invalid image input."""
    model = build_model(num_classes=len(CLASS_NAMES), weights=None)
    transform = get_eval_transform()
    with pytest.raises(ValueError):
        predict_image("not_an_image", model, transform, CLASS_NAMES)  # type: ignore[arg-type]
