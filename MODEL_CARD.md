# Model Card · Deep Learning Prediction Studio (CIFAR-10 ResNet18)

## Intended use
A reproducible classroom demonstration of image classification using two-stage PyTorch transfer learning (ResNet18 adapted to CIFAR-10). It is intended for learning about data splits, baselines, preprocessing parity, generalization tracking, error analysis, and Streamlit/FastAPI inference — **not** for real-world production decisions.

## Dataset and licence
- **Dataset and source:** CIFAR-10 (Alex Krizhevsky, 2009, University of Toronto), loaded reproducibly via `torchvision.datasets.CIFAR10`.
- **Licence/terms and permitted use:** Public academic computer-vision benchmark dataset (MIT / non-commercial research and educational use). Contains zero private or personally identifiable student/user data.
- **Class labels and label mapping:** 10 balanced object classes: `0: airplane`, `1: automobile`, `2: bird`, `3: cat`, `4: deer`, `5: dog`, `6: frog`, `7: horse`, `8: ship`, `9: truck`.
- **Train/validation/test split:** Deterministic stratified split (`seed=42`) totaling 1,500 images: **900 train** (90/class from official `train=True`), **300 validation** (30/class, strictly disjoint from `train=True`), and **300 held-out test** (30/class from official `train=False`, evaluated strictly once after all choices were fixed).
- **Known coverage gaps:** Low `32 × 32` native resolution; only 10 everyday object categories (no people, indoor objects, text, or medical imagery); small 90-image/class training subset limits visual diversity within each category.

## Model architecture
- **Pretrained backbone:** `torchvision.models.resnet18` (18-layer residual CNN, 11,181,642 total parameters).
- **Original pretraining weights:** `ResNet18_Weights.DEFAULT` (`IMAGENET1K_V1`, pretrained on ImageNet-1K).
- **New classification head:** `nn.Sequential(nn.Dropout(p=0.2), nn.Linear(512, 10))`.
- **Frozen or fine-tuned layers:** Two-stage training:
  - *Stage 1 (Epochs 1–5):* Backbone fully frozen; only `fc` trained (`5,130` trainable parameters, `0.05%`).
  - *Stage 2 (Epochs 6–8):* `layer4` + `fc` unfrozen (`8,398,858` trainable parameters, `75.11%`); `conv1`–`layer3` kept frozen.
- **Loss function and optimizer:** `nn.CrossEntropyLoss()` with `AdamW` (`weight_decay=1e-4`; Stage 1 `lr=1e-3`; Stage 2 differential LRs `1e-4` for `layer4` and `3e-4` for `fc`).

## Baseline and evaluation
- **Baseline and validation metric:** Majority-class `DummyClassifier` on validation split achieved **10.00% accuracy** and **0.0182 macro F1**. Stage 1 (frozen backbone) reached **66.00%** validation accuracy (`val_loss=1.1499`).
- **Best validation checkpoint/epoch:** **Epoch 8** (`stage2_finetune`), achieving **77.00% validation accuracy** and **0.6870 validation loss** (best on both metrics across all 8 epochs).
- **Held-out test metric (evaluated once on 300 untouched official test images):**
  - **Accuracy:** `74.67%` (`224 / 300`)
  - **Cross-Entropy Loss:** `0.7889`
  - **Macro Precision:** `0.7518` | **Macro Recall:** `0.7467` | **Macro F1:** `0.7437`
- **Per-class precision, recall and F1 (support = 30 per class):**
  - `airplane`: P=0.7667, R=0.7667, F1=0.7667
  - `automobile`: P=0.7879, R=0.8667, F1=0.8254
  - `bird`: P=0.8095, R=0.5667, F1=0.6667
  - `cat`: P=0.5556, R=0.5000, F1=0.5263
  - `deer`: P=0.6667, R=0.8000, F1=0.7273
  - `dog`: P=0.8333, R=0.6667, F1=0.7407
  - `frog`: P=0.6765, R=0.7667, F1=0.7188
  - `horse`: P=0.8846, R=0.7667, F1=0.8214
  - `ship`: P=0.7429, R=0.8667, F1=0.8000
  - `truck`: P=0.7941, R=0.9000, F1=0.8438
- **Confusion matrix:** Saved locally to `artifacts/confusion_matrix.png` and reproduced in full in `README.md`. Vehicles (`truck` 27/30, `automobile` 26/30, `ship` 26/30) show high diagonal concentration; small animals (`cat` 15/30, `bird` 17/30, `dog` 20/30) account for the largest error cluster.
- **Representative correct predictions:**
  - Held-out test index `871`: `automobile → automobile` (99.99% confidence)
  - Held-out test index `9412`: `ship → ship` (99.96% confidence)
  - Held-out test index `2445`: `frog → frog` (99.94% confidence)
  - Bundled sample `bird.png`: `bird → bird` (99.40% confidence, 69.7 ms on CPU)
  - Bundled sample `ship.png`: `ship → ship` (99.26% confidence, 77.3 ms on CPU)
- **Representative errors:**
  - Held-out test index `3450`: `truck → automobile` (98.12% confidence — overlapping cab silhouette)
  - Held-out test index `2262`: `bird → deer` (92.95% confidence — small bird blended into earthy background)
  - Held-out test index `4861`: `airplane → ship` (86.33% confidence — white/grey craft against blue backdrop)
  - Top confused pairs overall: `dog → cat` (5), `bird → cat` (5), `bird → deer` (4), `cat → frog` (4)
  - Bundled sample `cat.png`: `cat → ship` (59.96% confidence; `cat` ranked 3rd at 10.46%)

## Input preprocessing
- **Accepted file types:** PNG and JPEG (`.png`, `.jpg`, `.jpeg`) up to `2048 × 2048` pixels, verified with `PIL.Image.verify()` and `validate_image_upload()`.
- **Colour conversion:** Explicit `.convert("RGB")` so grayscale (`L`) and alpha (`RGBA`) images always become 3-channel RGB.
- **Resize/crop:** Bilinear resize of shortest side to `256`, followed by `CenterCrop(224)` (training additionally uses `RandomCrop(224)`, `RandomHorizontalFlip(0.5)`, and mild `ColorJitter`).
- **Tensor shape and dtype:** `[1, 3, 224, 224]` (`batch, channels, height, width`), `torch.float32`.
- **Normalization transform:** Scaled to `[0.0, 1.0]`, then standardized per channel with ImageNet `mean = [0.485, 0.456, 0.406]` and `std = [0.229, 0.224, 0.225]`.
- **How inference preprocessing matches training:** Both `train.py` (validation/test) and `inference.py` (Streamlit/FastAPI) call the exact same `get_eval_transform()` helper returning `ResNet18_Weights.DEFAULT.transforms()`.

## Compute and reproducibility
- **Python and PyTorch versions:** Python `3.10.0`, PyTorch `2.14.1+cpu`, TorchVision `0.29.2+cpu`.
- **Random seed:** `42` (seeded across `random`, `numpy`, `torch`, and `DataLoader` shuffling).
- **Device (CPU/GPU):** CPU (`Intel Core i5-8265U`, 4 cores / 8 threads); automatically uses CUDA if available.
- **Batch size and epochs:** `batch_size = 32`; `8` total epochs (`5` frozen + `3` partial fine-tuning); wall-clock runtime `452.4s` (~7.5 min). Single-image CPU inference latency: `~62–77 ms`.
- **Training configuration:** Saved automatically to `artifacts/training_config.json` (reproducible via `python train.py`).
- **Checkpoint location:** `artifacts/resnet18_cifar10_best.pt` (gitignored; generated locally by `python train.py`, loaded safely with `map_location="cpu"` and `weights_only=True`).

## Limitations and risks
- **Small-sample limitations:** Training on 90 images per class limits intra-class pose, lighting, and breed diversity and causes mild overfitting by Epoch 8 (`88.67%` train vs. `77.00%` val accuracy).
- **Class confusions:** Visually similar animals (`cat`, `dog`, `bird`, `frog`) and vehicles (`automobile`/`truck`, `airplane`/`ship`) are frequently confused because fine features disappear at `32 × 32` resolution.
- **Distribution shift & image-quality issues:** Real-world high-resolution photos, cropped/occluded objects, unusual lighting, or multi-object scenes differ from centered CIFAR-10 thumbnails.
- **Closed-set & confidence interpretation:** Softmax outputs always sum to 100% across the 10 classes. Unrelated images are forced into one of the 10 labels, and even in-domain mistakes can receive >90% confidence. A low-confidence warning (`< 50%`) is displayed in the app, but high confidence never guarantees accuracy.
- **Compute constraints & privacy:** Designed for CPU laptops with small subsets; no personal photos are stored or logged by the local Streamlit/FastAPI apps.

## When not to use this model
Do not use this classroom demo for safety-critical, medical, financial, security, surveillance, or other consequential decisions. A confidence score is not a guarantee that a prediction is correct.
