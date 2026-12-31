# Deep Learning Prediction Studio · CIFAR-10 Transfer Learning

A small, reproducible PyTorch transfer-learning project that classifies everyday object photos into the **10 CIFAR-10 categories** using a fine-tuned **ResNet18** backbone, exposed through an interactive **Streamlit** application and an optional **FastAPI** inference service.

> **Route chosen:** Transfer Learning (pretrained PyTorch `ResNet18` adapted to CIFAR-10)
> **Scope:** Teaching demonstration of a complete end-to-end deep-learning workflow — data split, baseline, two-stage training, generalization tracking, best validation checkpointing, single held-out test evaluation, error analysis, reusable inference, and app integration. Not a production decision system.

---

## 1. Task Definition

- **Prediction task:** 10-class supervised image classification (mutually exclusive object categories).
- **One input example:** A colour RGB image — either a `32 × 32` CIFAR-10 image during training/evaluation, or a user-uploaded/selected PNG or JPEG image (up to `2048 × 2048` px) during inference. Before entering the network, every input is converted to 3-channel RGB, resized/cropped to `224 × 224`, scaled to `[0, 1]`, and ImageNet-normalized into a `float32` tensor of shape `[3, 224, 224]`.
- **Output labels:** Softmax probabilities across the 10 CIFAR-10 classes, returning the top predicted label, top-3 class probabilities, a low-confidence warning flag (`< 50%`), and inference latency (ms).

| Class Index | Label | Meaning |
|---:|---|---|
| `0` | `airplane` | Fixed-wing aircraft / jets |
| `1` | `automobile` | Passenger cars / sedans / SUVs |
| `2` | `bird` | Wild or perched birds |
| `3` | `cat` | Domestic cats |
| `4` | `deer` | Deer / antlered quadrupeds |
| `5` | `dog` | Domestic dogs |
| `6` | `frog` | Frogs / toads |
| `7` | `horse` | Horses / ponies |
| `8` | `ship` | Boats, cargo ships, or naval vessels |
| `9` | `truck` | Pickup trucks, vans, and heavy transport trucks |

---

## 2. Dataset, Licence & Preprocessing

- **Dataset & source:** CIFAR-10 (Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, University of Toronto, 2009), downloaded automatically into `./data/` via `torchvision.datasets.CIFAR10`.
- **Licence / terms:** Public academic computer-vision benchmark dataset available for research and educational use (commonly referenced under MIT / academic non-commercial terms). Contains **no private personal data**.
- **Privacy & responsible data use:** Only public CIFAR-10 benchmark images and five classroom sample PNGs (`sample_images/`) are used. Raw datasets (`data/`) and trained weights (`artifacts/`) are excluded via `.gitignore`.

### Data Splits (Stratified & Strictly Disjoint)

All sampling is deterministic (`seed = 42`). The held-out test set is drawn exclusively from CIFAR-10's official `train=False` pool and is **never used** for training, hyperparameter tuning, stage comparison, or checkpoint selection.

| Split | Source Pool | Samples / Class | Total Samples | Share | Role |
|---|---|---:|---:|---:|---|
| **Train** | Official CIFAR-10 `train=True` | 90 | **900** | 60% | Parameter updates (augmented) |
| **Validation** | Official CIFAR-10 `train=True` (disjoint) | 30 | **300** | 20% | Generalization tracking & best checkpoint selection |
| **Held-Out Test** | Official CIFAR-10 `train=False` | 30 | **300** | 20% | Evaluated **ONCE** after all choices are fixed |

### Preprocessing & Data Augmentation

Inference (`inference.py`) uses the **exact same deterministic transform** (`ResNet18_Weights.DEFAULT.transforms()`) as validation and held-out testing so there is zero train/serve preprocessing skew.

| Stage | Transform Pipeline | Purpose |
|---|---|---|
| **Training** | `Resize(256)` → `RandomCrop(224)` → `RandomHorizontalFlip(p=0.5)` → `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15)` → `ToTensor()` → `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` | Matches ResNet18 input size & ImageNet statistics while reducing small-sample overfitting |
| **Validation, Held-Out Test & Inference** | `RGB conversion` → `Resize(256, bilinear)` → `CenterCrop(224)` → `ToTensor()` (float32 `[0, 1]`) → `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` | Deterministic, reproducible preprocessing matching pretrained ImageNet weights |

---

## 3. Architecture & Two-Stage Training Strategy

### Why This Architecture?

1. **Pretrained `ResNet18` Backbone (`ResNet18_Weights.DEFAULT` / `IMAGENET1K_V1`):**
   - ResNet18 is an 18-layer convolutional neural network with **residual skip connections** (`y = F(x) + x`) that stabilize gradient flow while keeping compute small enough for a CPU laptop (11.18M total parameters, ~45 MB weights).
   - Training a deep CNN from scratch on 900 images would severely overfit. Reusing ImageNet-1K features transfers general edge, colour, texture, and shape detectors directly to CIFAR-10.
2. **Custom Regularized Classification Head:**
   - The original 1,000-class ImageNet linear layer (`fc`) is replaced with:
     ```text
     AdaptiveAvgPool2d (512-dim feature vector)
       └── Dropout(p=0.2)
       └── Linear(512 -> 10)
     ```
   - `Dropout(p=0.2)` randomly zeroes 20% of pooled features during training to discourage memorizing the 900 training images.
3. **Two-Stage Transfer Learning (Stretch Experiment — Frozen Baseline vs. Partial Fine-Tuning):**
   - **Stage 1 (Epochs 1–5 · Frozen Backbone):** All convolutional layers are frozen (`requires_grad = False`). Only the new head (`5,130` parameters = `0.05%` of total) is trained with `lr = 1e-3`. This safely aligns the randomly initialized classification head before touching pretrained filters.
   - **Stage 2 (Epochs 6–8 · Partial Fine-Tuning):** `layer4` (the highest-level semantic residual block) is unfrozen alongside `fc` (`8,398,858` trainable parameters = `75.11%`), using **differential learning rates** (`1e-4` for `layer4`, `3e-4` for `fc`) so high-level object representations adapt to upscaled `32 × 32` CIFAR-10 textures without corrupting lower-level edge detectors in `conv1`–`layer3`.

### Training Configuration & Environment

| Setting | Value |
|---|---|
| Loss function | `nn.CrossEntropyLoss()` (combines `LogSoftmax` + negative log-likelihood) |
| Optimizer | `AdamW` (`weight_decay = 1e-4`) |
| Learning rates | Stage 1 head: `1e-3` · Stage 2 `layer4`: `1e-4`, head: `3e-4` |
| Batch size | `32` |
| Epochs | `8` total (`5` frozen + `3` partial fine-tuning) |
| Random seed | `42` (Python, NumPy, PyTorch, DataLoader generator) |
| Hardware / Device | CPU (`Intel Core i5-8265U`, 4 cores / 8 threads, `device="cpu"`) |
| Software | Python `3.10.0`, PyTorch `2.14.1+cpu`, TorchVision `0.29.2+cpu` |
| Wall-clock training time | `452.4 seconds` (~7.5 minutes on CPU) |

---

## 4. Baseline, Generalization & Checkpoint Selection

### Baseline & Stage Comparison (Validation Split · 300 images)

| Model / Stage | Trainable Params | Best Val Accuracy | Best Val Loss | Val Macro F1 | Gain over Baseline |
|---|---:|---:|---:|---:|---:|
| **Majority-Class Baseline** (`DummyClassifier`) | 0 | **10.00%** | — | 0.0182 | — |
| **Stage 1: Frozen ResNet18 Backbone** (Epochs 1–5) | 5,130 (0.05%) | **66.00%** | 1.1499 | — | +56.00 pp |
| **Stage 2: Partial Fine-Tune `layer4` + `fc`** (Epochs 6–8) | 8,398,858 (75.11%) | **77.00%** | **0.6870** | — | **+67.00 pp** |

### Epoch-by-Epoch Learning Curve Log

Running `python train.py` saves the full two-panel curve plot to `artifacts/learning_curve.png`.

| Epoch | Stage | Train Loss | Train Acc | Val Loss | Val Acc | Checkpoint Status |
|---:|---|---:|---:|---:|---:|---|
| 1 | `stage1_frozen` | 2.2483 | 18.11% | 1.9220 | 39.33% | Saved |
| 2 | `stage1_frozen` | 1.7429 | 42.67% | 1.5451 | 55.67% | Saved |
| 3 | `stage1_frozen` | 1.4878 | 50.78% | 1.3656 | 55.33% | — |
| 4 | `stage1_frozen` | 1.3156 | 58.11% | 1.2625 | 59.67% | Saved |
| 5 | `stage1_frozen` | 1.2053 | 63.56% | 1.1499 | 66.00% | Saved |
| 6 | `stage2_finetune` | 0.9279 | 71.11% | 0.7920 | 72.67% | Saved |
| 7 | `stage2_finetune` | 0.5683 | 82.44% | 0.7520 | 73.00% | Saved |
| **8** | **`stage2_finetune`** | **0.4023** | **88.67%** | **0.6870** | **77.00%** | **Best Selected** |

### Generalization Analysis (Underfitting vs. Overfitting vs. Useful Learning)

- **Stage 1 (Epochs 1–5 — Mild Underfitting, Healthy Regularization):** Both training and validation loss decrease steadily (`2.25 → 1.21` train; `1.92 → 1.15` val), and validation accuracy is slightly *higher* than training accuracy. This is expected because training applies `Dropout(0.2)` + `RandomCrop` + `ColorJitter` while validation runs deterministically without dropout. However, validation accuracy slows around `66.0%` because frozen ImageNet features are tuned for sharp `224 × 224` photos rather than upscaled `32 × 32` CIFAR-10 objects.
- **Stage 2 (Epochs 6–8 — Useful Learning with Early Overfitting Signal):** Unfreezing `layer4` causes an immediate drop in validation loss (`1.1499 → 0.7920 → 0.6870`) and a **+11.00 percentage point** jump in validation accuracy (`66.00% → 77.00%`), proving the model is **learning genuinely useful task features**. By Epoch 8, training accuracy (`88.67%`) pulls `11.67 pp` ahead of validation accuracy (`77.00%`) and train loss (`0.4023`) is notably lower than validation loss (`0.6870`), signaling the **early onset of overfitting** on 900 training images. Stopping at Epoch 8 captures peak generalization before validation loss begins rising.
- **Why Epoch 8 Was Selected:** Checkpoint selection is automated strictly on validation performance (highest validation accuracy, tie-broken by lowest validation loss). Epoch 8 (`stage2_finetune`) achieved both the **highest validation accuracy (`77.00%`)** and the **lowest validation loss (`0.6870`)**, and was saved to `artifacts/resnet18_cifar10_best.pt` along with its full configuration in `artifacts/training_config.json`.

---

## 5. Held-Out Test Evaluation (Evaluated ONCE)

After all training and checkpoint selection finished, `artifacts/resnet18_cifar10_best.pt` was reloaded from disk and evaluated **strictly once** on the 300 untouched official CIFAR-10 test images.

### Overall Held-Out Metrics

| Metric | Held-Out Test Score | Interpretation |
|---|---:|---|
| **Accuracy** | **74.67%** (`224 / 300`) | +64.67 pp above the 10% majority baseline; within 2.33 pp of validation accuracy (77.00%), confirming honest generalization |
| **Cross-Entropy Loss** | **0.7889** | Penalizes overconfident errors; close to best validation loss (0.6870) |
| **Macro Precision** | **0.7518** | Average positive predictive value equally weighted across all 10 classes |
| **Macro Recall** | **0.7467** | Average detection rate equally weighted across all 10 classes |
| **Macro F1** | **0.7437** | Harmonic mean of precision and recall across all 10 classes — exposes weak classes (like `cat`) that overall accuracy alone can hide |

### Per-Class Results (Support = 30 images per class)

| Class | Precision | Recall | F1-Score | Support | Observation |
|---|---:|---:|---:|---:|---|
| `truck` | 0.7941 | **0.9000** | **0.8438** | 30 | Strongest class; boxy silhouettes & wheels are distinctive |
| `automobile` | 0.7879 | 0.8667 | 0.8254 | 30 | High recall; occasional confusion only with `truck` (3) |
| `horse` | **0.8846** | 0.7667 | 0.8214 | 30 | Highest precision; distinct elongated body & legs |
| `ship` | 0.7429 | 0.8667 | 0.8000 | 30 | Strong recall; blue horizon sometimes overlaps with `airplane` (3) |
| `airplane` | 0.7667 | 0.7667 | 0.7667 | 30 | Solid overall; 3 planes confused with `ship` |
| `dog` | 0.8333 | 0.6667 | 0.7407 | 30 | High precision when predicted, but 5 dogs mislabeled as `cat` |
| `deer` | 0.6667 | 0.8000 | 0.7273 | 30 | Good recall, lower precision (birds & cats sometimes predicted as `deer`) |
| `frog` | 0.6765 | 0.7667 | 0.7188 | 30 | Earth-toned textures attract false positives from `cat` (4) and `deer` (3) |
| `bird` | 0.8095 | 0.5667 | 0.6667 | 30 | Low recall: small birds blend into foliage and look like `cat` (5) or `deer` (4) |
| `cat` | **0.5556** | **0.5000** | **0.5263** | 30 | Weakest class: loses fine fur/facial details at `32 × 32` px |

### Held-Out Test Confusion Matrix (Rows = Actual, Columns = Predicted)

Also saved as a heatmap to `artifacts/confusion_matrix.png`.

| Actual \ Pred | air | auto | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **airplane** | **23** | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 3 | 1 |
| **automobile** | 1 | **26** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| **bird** | 1 | 0 | **17** | 5 | 4 | 0 | 2 | 0 | 1 | 0 |
| **cat** | 1 | 1 | 0 | **15** | 3 | 3 | 4 | 0 | 1 | 2 |
| **deer** | 1 | 0 | 0 | 0 | **24** | 0 | 3 | 2 | 0 | 0 |
| **dog** | 0 | 0 | 1 | 5 | 1 | **20** | 2 | 1 | 0 | 0 |
| **frog** | 0 | 1 | 2 | 0 | 2 | 0 | **23** | 0 | 2 | 0 |
| **horse** | 0 | 0 | 0 | 2 | 2 | 1 | 0 | **23** | 1 | 1 |
| **ship** | 3 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | **26** | 0 |
| **truck** | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | **27** |

---

## 6. Error Analysis, Example Predictions & Known Failure Cases

### Top Confused Class Pairs (Held-Out Test Set · 76 total errors)

1. `dog → cat` (5 errors) and `cat → dog` (3 errors) — nearly identical fur textures, poses, and indoor/grass backgrounds at `32 × 32`.
2. `bird → cat` (5 errors) and `bird → deer` (4 errors) — small camouflaged birds lose beak/wing outlines when upscaled 7×.
3. `cat → frog` (4 errors) and `deer → frog` (3 errors) — crouched/close-up animal poses against mottled green/brown backgrounds.
4. `airplane → ship` (3 errors) and `ship → airplane` (3 errors) — symmetric confusion caused by white/grey hulls/fuselages against blue sky or ocean.
5. `automobile → truck` (3 errors) and `truck → automobile` (2 errors) — pickup trucks, SUVs, and front-view cabs share nearly identical shapes.

### Representative Held-Out Test Errors (`artifacts/test_predictions.csv`)

| CIFAR-10 Test Index | Actual | Predicted | Confidence | Likely Cause |
|---:|---|---|---:|---|
| `3450` | `truck` | `automobile` | 98.12% | Vehicle subtype overlap (front/compact truck cab looks like a car) |
| `2155` | `truck` | `ship` | 94.92% | Large flat container/trailer silhouette against light sky mimics a ship hull |
| `2262` | `bird` | `deer` | 92.95% | Brown/tan natural background + thin legs/branches resemble a deer silhouette |
| `9327` | `bird` | `frog` | 92.89% | Small crouched bird in green/brown foliage matches frog texture cues |
| `4861` | `airplane` | `ship` | 86.33% | Aircraft fuselage over blue background mimics a boat on water |
| `5890` | `cat` | `truck` | 81.39% | Close-up cropped/boxy background edge dominates blurred 32×32 fur pixels |

### Example Predictions on Bundled `sample_images/` (via `inference.py` on CPU)

| Sample File | Expected Class | Predicted Class | Top Confidence | Top-3 Outputs | CPU Latency | Status |
|---|---|---|---:|---|---:|---|
| `airplane.png` | `airplane` | `airplane` | **71.15%** | airplane (71.2%), ship (15.1%), bird (6.4%) | 75.4 ms | Correct |
| `automobile.png` | `automobile` | `automobile` | **88.36%** | automobile (88.4%), ship (4.3%), airplane (3.9%) | 62.3 ms | Correct |
| `bird.png` | `bird` | `bird` | **99.40%** | bird (99.4%), dog (0.2%), cat (0.1%) | 69.7 ms | Correct |
| `ship.png` | `ship` | `ship` | **99.26%** | ship (99.3%), airplane (0.5%), bird (0.1%) | 77.3 ms | Correct |
| `cat.png` | `cat` | `ship` | **59.96%** | ship (60.0%), truck (23.1%), cat (10.5%) | 76.2 ms | **Failure case** |

> **Honest failure note on `cat.png`:** Even among the five bundled starter images, `cat.png` is misclassified as `ship` (with `cat` ranked 3rd at 10.5%). This mirrors our held-out test finding where `cat` has the lowest recall (`50.0%`) due to tiny 32×32 resolution and background-dominated features.

### Known Failure Cases & Limitations

1. **Severe Upscaling Blur (`32 × 32 → 224 × 224`):** Enlarging tiny CIFAR-10 images by 7× blurs ears, eyes, beaks, and paws, making animal classes (`cat`, `bird`, `dog`) significantly harder than vehicles (`truck`, `automobile`, `ship`).
2. **Closed-Set Assumption (Out-of-Distribution Overconfidence):** Softmax forces probabilities across the 10 CIFAR-10 classes to sum to 100%. Uploading a portrait, textbook, or chair will still output one of the 10 labels — often with high confidence. The Streamlit app displays a banner warning users of this limitation and triggers a low-confidence alert below `50%`.
3. **Uncalibrated High-Confidence Errors:** As shown in the error table (`98.1%` confidence on `truck → automobile`), softmax confidence is **not** a calibrated probability of correctness.
4. **Small Training Subset (90 images/class):** Using 900 of CIFAR-10's 50,000 training images keeps CPU runtime under 8 minutes, but increases variance compared to training on the full dataset.
5. **Domain Shift on Real-World High-Res Photos:** High-resolution modern smartphone photos with complex lighting, multiple objects, or heavy cropping differ from centered 32×32 CIFAR-10 thumbnails.

---

## 7. Project Structure

```text
deep-learning-prediction-studio/
├── train.py                         # Stratified split, baseline, 2-stage training, curves & single test eval
├── inference.py                     # Reusable checkpoint loader, image validator & predict_image()
├── app.py                           # Streamlit UI (sample picker + upload, latency, confidence, eval dashboard)
├── api.py                           # Optional stretch: FastAPI /health and /predict inference endpoints
├── tests/
│   └── test_inference_contracts.py  # Pytest contract tests (no checkpoint required)
├── sample_images/                   # 5 ready-to-test CIFAR-10 PNGs (airplane, automobile, bird, cat, ship)
├── MODEL_CARD.md                    # Complete model card with dataset, metrics, preprocessing & risks
├── README.md                        # Full project documentation & written explanation
├── requirements.txt                 # Reproducible Python dependencies
├── .gitignore                       # Excludes data/, artifacts/, *.pt, .venv/, __pycache__/
├── data/                            # Auto-downloaded CIFAR-10 (gitignored — do not commit)
└── artifacts/                       # Saved checkpoint, plots, CSV & JSON metrics (gitignored — do not commit)
```

---

## 8. Setup, Run & Verification Instructions

### 1. Clone and Create a Virtual Environment

**Windows (PowerShell):**
```powershell
git clone <your-repo-url>
cd deep-learning-prediction-studio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Optional faster CPU-only PyTorch install:
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone <your-repo-url>
cd deep-learning-prediction-studio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Run Contract Tests (Works Before Training)

```bash
python -m pytest -v
```
All 7 tests validate RGB/grayscale/RGBA input handling, invalid/oversized image rejection (`> 2048 px`), bundled `sample_images/` integrity, and the `predict_image()` output contract.

### 3. Train, Select Best Checkpoint & Evaluate Held-Out Test Set

```bash
python train.py
```
This automatically downloads CIFAR-10 (~170 MB) into `data/` and pretrained ResNet18 weights (~45 MB) into the Torch cache, runs Stage 1 (5 frozen epochs) + Stage 2 (3 partial fine-tuning epochs), evaluates the held-out test set once, and writes all outputs to `artifacts/`:
- `artifacts/resnet18_cifar10_best.pt`
- `artifacts/learning_curve.png`
- `artifacts/confusion_matrix.png`
- `artifacts/test_predictions.csv`
- `artifacts/training_config.json`
- `artifacts/metrics_summary.json`

*Faster smoke-test option for very slow CPUs:*
```bash
python train.py --train-per-class 30 --val-per-class 10 --test-per-class 10 --frozen-epochs 2 --finetune-epochs 1
```

### 4. Launch the Streamlit Prediction Studio

```bash
streamlit run app.py
```
- **Tab 1 (`Predict Image`):** Pick one of the 5 bundled `sample_images/` or upload your own PNG/JPEG to view the predicted class, confidence score, CPU latency (ms), low-confidence warning (`< 50%`), and top-3 probability bar chart.
- **Tab 2 (`Model & Evaluation`):** Inspect baseline vs. Stage 1 vs. Stage 2 vs. held-out test metrics, learning curves, confusion matrix, per-class report, and training configuration.

### 5. Optional Stretch: Run the FastAPI Inference Endpoint

```bash
uvicorn api:app --reload
```
- Health check: `GET http://127.0.0.1:8000/health`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`
- Predict image: `POST http://127.0.0.1:8000/predict` (multipart form field `file`)

---

## 9. Compute Requirements

- **Minimum hardware:** Any standard CPU-only laptop (tested on Intel Core i5-8265U, 4 cores, 8 threads, no GPU).
- **Disk space:** ~250 MB temporary space for CIFAR-10 download (`data/`), ResNet18 pretrained weights cache, and saved checkpoint (`artifacts/resnet18_cifar10_best.pt`, ~43 MB).
- **Runtime:** ~7.5 minutes total for full 8-epoch two-stage training on CPU; ~65–80 ms per single-image prediction on CPU.
- **Optional GPU:** `train.py` and `inference.py` automatically detect CUDA if available (`torch.cuda.is_available()`).
