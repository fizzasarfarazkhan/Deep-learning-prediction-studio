"""
Streamlit App · Deep Learning Prediction Studio (CIFAR-10 ResNet18)
===================================================================
Run:
    streamlit run app.py

Features:
- Select a bundled CIFAR-10 sample image OR upload your own PNG/JPEG.
- Validates uploaded images (integrity + max 2048 x 2048 dimension check).
- Displays top predicted class, model confidence, inference latency (ms),
  low-confidence warning banner (< 50%), and Top-3 confidence bar chart.
- Includes a Model & Evaluation tab showing metrics, learning curves,
  and the held-out test confusion matrix when local artifacts exist.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

from inference import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    LOW_CONFIDENCE_THRESHOLD,
    MAX_IMAGE_DIMENSION,
    PROJECT_ROOT,
    load_model,
    predict_image,
    validate_image_upload,
)

SAMPLE_IMAGES_DIR = PROJECT_ROOT / "sample_images"

st.set_page_config(
    page_title="Deep Learning Prediction Studio",
    page_icon="🧠",
    layout="wide",
)


@st.cache_resource
def get_model_bundle():
    """Load the saved checkpoint once and cache across Streamlit reruns."""
    return load_model()


def load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


# --- Sidebar ---
with st.sidebar:
    st.header("Model Info")
    st.markdown(
        """
        - **Route:** Transfer Learning (PyTorch)
        - **Backbone:** Pretrained ResNet18 (`IMAGENET1K_V1`)
        - **Head:** `Dropout(0.2)` → `Linear(512, 10)`
        - **Training:** Stage 1 Frozen Backbone → Stage 2 Partial Fine-Tune (`layer4` + `fc`)
        - **Input Preprocessing:** RGB → Resize(256) → CenterCrop(224) → ImageNet Normalize
        """
    )
    st.subheader("10 CIFAR-10 Classes")
    st.write(", ".join(f"`{name}`" for name in CLASS_NAMES))
    st.caption(
        "Teaching demonstration only. Do not use confidence scores for safety-critical decisions."
    )


st.title("🧠 Deep Learning Prediction Studio")
st.write(
    "Classify everyday object photos into the **10 CIFAR-10 categories** using a fine-tuned "
    "**ResNet18** transfer-learning model."
)

tab_predict, tab_eval = st.tabs(["🔍 Predict Image", "📊 Model & Evaluation"])

# ==============================================================================
# Tab 1: Image Input & Live Prediction
# ==============================================================================
with tab_predict:
    st.info(
        "This model was trained on 32×32 CIFAR-10 object categories. If you upload an unrelated "
        "photo (for example, a person, document, or indoor furniture), the model must still choose "
        "one of the ten CIFAR-10 labels, so that prediction may not be meaningful."
    )

    input_mode = st.radio(
        "How would you like to provide an image?",
        options=["Select a bundled sample image", "Upload a PNG or JPEG image"],
        horizontal=True,
    )

    image: Image.Image | None = None
    image_caption = ""

    if input_mode == "Select a bundled sample image":
        sample_files = sorted(SAMPLE_IMAGES_DIR.glob("*.png")) if SAMPLE_IMAGES_DIR.exists() else []
        if not sample_files:
            st.warning("No sample images found in `sample_images/`. Switch to upload mode.")
        else:
            selected_name = st.selectbox(
                "Choose a sample CIFAR-10 image",
                options=[p.name for p in sample_files],
                format_func=lambda name: f"{name} (sample class: {Path(name).stem})",
            )
            selected_path = SAMPLE_IMAGES_DIR / selected_name
            with Image.open(selected_path) as opened:
                image = opened.convert("RGB")
            image_caption = f"Sample image: {selected_name} · {image.width} × {image.height} px"
    else:
        uploaded_file = st.file_uploader(
            "Choose a PNG or JPEG image",
            type=["png", "jpg", "jpeg"],
            help=f"Maximum supported size: {MAX_IMAGE_DIMENSION} × {MAX_IMAGE_DIMENSION} pixels.",
        )
        if uploaded_file is None:
            st.caption("No file uploaded yet. Choose an image above to run inference.")
        else:
            try:
                with Image.open(uploaded_file) as verify_img:
                    verify_img.verify()
                uploaded_file.seek(0)
                with Image.open(uploaded_file) as opened:
                    image = opened.convert("RGB")
                image_caption = f"Uploaded: {uploaded_file.name} · {image.width} × {image.height} px"
            except (UnidentifiedImageError, OSError, ValueError):
                st.error("This file could not be decoded as a valid PNG or JPEG image.")
                image = None

    if image is not None:
        if not validate_image_upload(image):
            st.error(
                f"Please use an image no larger than {MAX_IMAGE_DIMENSION} × {MAX_IMAGE_DIMENSION} pixels."
            )
            st.stop()

        col_img, col_pred = st.columns([1, 1.3], gap="large")
        with col_img:
            st.image(image, caption=image_caption, width=320)

        with col_pred:
            try:
                with st.spinner("Loading model checkpoint and running inference..."):
                    model, image_transform, class_names, metadata = get_model_bundle()
                    result = predict_image(image, model, image_transform, class_names, top_k=3)

                m1, m2 = st.columns(2)
                m1.metric(
                    label="Predicted Class",
                    value=result["top_class"],
                    delta=f"{result['top_confidence']:.1%} confidence",
                )
                m2.metric(
                    label="Inference Latency",
                    value=f"{result['latency_ms']:.1f} ms",
                    delta=f"Device: {metadata.get('device', 'cpu')}",
                )

                if result["low_confidence"]:
                    st.warning(
                        f"Low confidence prediction ({result['top_confidence']:.1%} < "
                        f"{LOW_CONFIDENCE_THRESHOLD:.0%}). The image may be ambiguous or outside "
                        "the ten CIFAR-10 categories."
                    )

                st.subheader("Top-3 Predicted Probabilities")
                preds_df = pd.DataFrame(result["predictions"])
                chart_df = preds_df.set_index("class_name")[["confidence"]]
                st.bar_chart(chart_df)

                display_df = preds_df.copy()
                display_df["confidence"] = display_df["confidence"].map(lambda p: f"{p:.2%}")
                display_df.columns = ["Class", "Probability"]
                st.dataframe(display_df, hide_index=True, width="stretch")

                st.caption(
                    "Probabilities come from softmax over the 10 CIFAR-10 classes. "
                    "High confidence does not guarantee correctness."
                )
            except FileNotFoundError as error:
                st.error("Trained model checkpoint not found.")
                st.code(str(error))
                st.info("Run `python train.py` in your terminal to train and save the checkpoint.")
            except ValueError as error:
                st.error(f"Input validation failed: {error}")

# ==============================================================================
# Tab 2: Model & Evaluation Overview
# ==============================================================================
with tab_eval:
    metrics = load_json_if_exists(ARTIFACTS_DIR / "metrics_summary.json")
    config = load_json_if_exists(ARTIFACTS_DIR / "training_config.json")

    if metrics is None:
        st.info(
            "No local evaluation artifacts found yet. Run `python train.py` to generate "
            "`artifacts/metrics_summary.json`, learning curves, and the held-out confusion matrix."
        )
    else:
        baseline = metrics["baseline_validation"]
        best_ckpt = metrics["best_checkpoint"]
        test_res = metrics["held_out_test"]
        stages = metrics["stage_comparison_validation"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Majority Baseline (Val)", f"{baseline['accuracy']:.1%}")
        c2.metric("Stage 1 Frozen (Best Val)", f"{stages['stage1_frozen_best_val_accuracy']:.1%}")
        c3.metric(
            "Best Checkpoint (Val)",
            f"{best_ckpt['val_accuracy']:.1%}",
            delta=f"Epoch {best_ckpt['epoch']} ({best_ckpt['stage']})",
        )
        c4.metric(
            "Held-Out Test Accuracy",
            f"{test_res['accuracy']:.1%}",
            delta=f"Macro F1: {test_res['macro_f1']:.3f}",
        )

        curve_path = ARTIFACTS_DIR / "learning_curve.png"
        cm_path = ARTIFACTS_DIR / "confusion_matrix.png"
        img_col1, img_col2 = st.columns(2)
        if curve_path.exists():
            with img_col1:
                st.subheader("Learning Curves")
                st.image(str(curve_path), width="stretch")
        if cm_path.exists():
            with img_col2:
                st.subheader("Held-Out Test Confusion Matrix")
                st.image(str(cm_path), width="stretch")

        st.subheader("Per-Class Held-Out Test Metrics")
        per_class_df = pd.DataFrame.from_dict(test_res["per_class"], orient="index")
        per_class_df.index.name = "Class"
        st.dataframe(per_class_df, width="stretch")

        if config is not None:
            with st.expander("Training Configuration & Environment"):
                st.json(config)
