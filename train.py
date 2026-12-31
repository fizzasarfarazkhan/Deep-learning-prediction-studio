"""
Reproducible Transfer-Learning Training Pipeline (ResNet18 on CIFAR-10)
=======================================================================
Complete deep-learning workflow:
1. Download official CIFAR-10 into `data/` (gitignored) and build deterministic,
   stratified, disjoint Train / Validation / Held-Out Test splits.
2. Compute a simple Majority-Class Baseline on the validation split.
3. Stage 1 (Frozen Backbone): Train only the new Dropout + 10-class linear head.
4. Stage 2 (Partial Fine-Tuning): Unfreeze `layer4` + classification head with
   differential learning rates to test whether gentle adaptation improves validation.
5. Track train/validation loss & accuracy every epoch, plot learning curves, and
   save ONLY the best validation checkpoint + configuration to `artifacts/`.
6. Evaluate the held-out test set ONCE using the reloaded best checkpoint.
7. Save per-class metrics, confusion matrix, row-level test predictions,
   representative errors/correct examples, and sample-image predictions.

Run:
    python train.py
    python train.py --train-per-class 90 --val-per-class 30 --test-per-class 30
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import platform
import random
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights

from inference import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    DEFAULT_CHECKPOINT_PATH,
    PROJECT_ROOT,
    build_model,
    get_eval_transform,
    load_model,
    predict_from_path,
)

DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_IMAGES_DIR = PROJECT_ROOT / "sample_images"


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_train_transform() -> transforms.Compose:
    """
    Training transform with lightweight data augmentation matched to ResNet18.

    Augmentations (RandomHorizontalFlip + mild ColorJitter) reduce overfitting
    on small samples while preserving ImageNet resize/normalization statistics.
    """
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def build_stratified_indices(
    targets: list[int],
    counts_per_class: list[int],
    seed: int,
) -> list[list[int]]:
    """
    Split dataset indices into disjoint stratified groups with exact per-class counts.
    """
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {c: [] for c in range(len(CLASS_NAMES))}
    for idx, label in enumerate(targets):
        by_class[int(label)].append(idx)

    splits: list[list[int]] = [[] for _ in counts_per_class]
    total_needed = sum(counts_per_class)

    for c in range(len(CLASS_NAMES)):
        class_indices = by_class[c]
        if len(class_indices) < total_needed:
            raise ValueError(
                f"Class {CLASS_NAMES[c]} only has {len(class_indices)} items, "
                f"but {total_needed} were requested."
            )
        rng.shuffle(class_indices)
        offset = 0
        for split_idx, count in enumerate(counts_per_class):
            splits[split_idx].extend(class_indices[offset : offset + count])
            offset += count

    for split in splits:
        rng.shuffle(split)
    return splits


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a model on a DataLoader without gradient computation."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[int] = []
    all_preds: list[int] = []
    all_confidences: list[float] = []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            probs = torch.softmax(logits, dim=1)
            confidences, preds = probs.max(dim=1)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_targets.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_confidences.extend(confidences.cpu().tolist())

    avg_loss = total_loss / max(1, total_samples)
    accuracy = accuracy_score(all_targets, all_preds)
    return {
        "loss": float(avg_loss),
        "accuracy": float(accuracy),
        "targets": all_targets,
        "predictions": all_preds,
        "confidences": all_confidences,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return (average_loss, training_accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total_samples += batch_size

    return total_loss / max(1, total_samples), correct / max(1, total_samples)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def plot_learning_curves(
    history: list[dict[str, Any]],
    best_epoch: int,
    frozen_epochs: int,
    output_path: Path,
) -> None:
    """Save a 2-panel learning curve plot (Loss and Accuracy for Train vs Validation)."""
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_accuracy"] * 100.0 for row in history]
    val_acc = [row["val_accuracy"] * 100.0 for row in history]

    best_row = next(row for row in history if row["epoch"] == best_epoch)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Panel 1: Loss
    ax_loss.plot(epochs, train_loss, marker="o", linewidth=2, label="Train Loss")
    ax_loss.plot(epochs, val_loss, marker="s", linewidth=2, label="Validation Loss")
    ax_loss.scatter(
        [best_epoch],
        [best_row["val_loss"]],
        color="crimson",
        s=110,
        zorder=5,
        marker="*",
        label=f"Best Checkpoint (Epoch {best_epoch})",
    )
    if 0 < frozen_epochs < len(epochs):
        ax_loss.axvline(
            x=frozen_epochs + 0.5,
            color="gray",
            linestyle="--",
            linewidth=1.2,
            label="Unfreeze layer4 (Stage 2)",
        )
    ax_loss.set_title("Training vs. Validation Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.set_xticks(epochs)
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8)

    # Panel 2: Accuracy
    ax_acc.plot(epochs, train_acc, marker="o", linewidth=2, label="Train Accuracy")
    ax_acc.plot(epochs, val_acc, marker="s", linewidth=2, label="Validation Accuracy")
    ax_acc.scatter(
        [best_epoch],
        [best_row["val_accuracy"] * 100.0],
        color="crimson",
        s=110,
        zorder=5,
        marker="*",
        label=f"Best Val Acc ({best_row['val_accuracy']:.1%})",
    )
    if 0 < frozen_epochs < len(epochs):
        ax_acc.axvline(
            x=frozen_epochs + 0.5,
            color="gray",
            linestyle="--",
            linewidth=1.2,
            label="Unfreeze layer4 (Stage 2)",
        )
    ax_acc.set_title("Training vs. Validation Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_xticks(epochs)
    ax_acc.set_ylim(0, 105)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(fontsize=8)

    fig.suptitle("ResNet18 Transfer Learning on CIFAR-10 · Learning Curves", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    targets: list[int],
    predictions: list[int],
    output_path: Path,
) -> np.ndarray:
    """Build, plot, and save the 10x10 held-out test confusion matrix."""
    matrix = confusion_matrix(targets, predictions, labels=list(range(len(CLASS_NAMES))))
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    ax.set_title("Held-Out Test Set Confusion Matrix (CIFAR-10 · 300 images)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a ResNet18 transfer-learning classifier on CIFAR-10."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-per-class", type=int, default=90, help="Training images per class (default: 90 -> 900 total)")
    parser.add_argument("--val-per-class", type=int, default=30, help="Validation images per class (default: 30 -> 300 total)")
    parser.add_argument("--test-per-class", type=int, default=30, help="Held-out test images per class (default: 30 -> 300 total)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--frozen-epochs", type=int, default=5, help="Stage 1 epochs with frozen backbone")
    parser.add_argument("--finetune-epochs", type=int, default=3, help="Stage 2 epochs unfreezing layer4 + head")
    parser.add_argument("--lr-head-stage1", type=float, default=1e-3)
    parser.add_argument("--lr-backbone-stage2", type=float, default=1e-4)
    parser.add_argument("--lr-head-stage2", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--skip-finetune", action="store_true", help="Only run Stage 1 (frozen backbone)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Seed: {args.seed}")
    print("Loading CIFAR-10 dataset (auto-downloads into ./data if not present)...")

    train_transform = get_train_transform()
    eval_transform = get_eval_transform()

    # Official CIFAR-10 training pool (50,000 images) -> split into disjoint Train & Validation
    train_pool_aug = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=True, transform=train_transform)
    train_pool_eval = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=False, transform=eval_transform)
    # Official CIFAR-10 test pool (10,000 images) -> reserved strictly for final held-out evaluation
    test_pool_eval = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=True, transform=eval_transform)

    train_indices, val_indices = build_stratified_indices(
        targets=train_pool_aug.targets,
        counts_per_class=[args.train_per_class, args.val_per_class],
        seed=args.seed,
    )
    (test_indices,) = build_stratified_indices(
        targets=test_pool_eval.targets,
        counts_per_class=[args.test_per_class],
        seed=args.seed + 100,
    )

    assert set(train_indices).isdisjoint(set(val_indices)), "Train and validation indices overlap!"

    train_dataset = Subset(train_pool_aug, train_indices)
    val_dataset = Subset(train_pool_eval, val_indices)
    test_dataset = Subset(test_pool_eval, test_indices)

    train_targets = [train_pool_aug.targets[i] for i in train_indices]
    val_targets = [train_pool_eval.targets[i] for i in val_indices]
    test_targets = [test_pool_eval.targets[i] for i in test_indices]

    print(
        f"Splits ready -> Train: {len(train_dataset)} ({args.train_per_class}/class) | "
        f"Validation: {len(val_dataset)} ({args.val_per_class}/class) | "
        f"Held-out Test: {len(test_dataset)} ({args.test_per_class}/class)"
    )

    # Step 4: Simple Baseline on Validation Split (Majority Class)
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(np.zeros((len(train_targets), 1)), train_targets)
    baseline_val_preds = dummy.predict(np.zeros((len(val_targets), 1)))
    baseline_val_acc = float(accuracy_score(val_targets, baseline_val_preds))
    _, _, baseline_macro_f1, _ = precision_recall_fscore_support(
        val_targets, baseline_val_preds, average="macro", zero_division=0
    )
    print(
        f"\n[Baseline] Majority-class predictor on validation split: "
        f"accuracy={baseline_val_acc:.2%}, macro_f1={baseline_macro_f1:.4f}"
    )

    # DataLoaders (num_workers=0 keeps Windows + CPU deterministic and lightweight)
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, generator=g, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Step 5: Model & Two-Stage Transfer Learning Setup
    print("\nLoading pretrained ResNet18 (ResNet18_Weights.DEFAULT)...")
    model = build_model(
        num_classes=len(CLASS_NAMES),
        dropout=args.dropout,
        weights=ResNet18_Weights.DEFAULT,
    )

    # Stage 1: Freeze all backbone layers; train only the new classification head (`model.fc`)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True

    total_params, stage1_trainable = count_parameters(model)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.fc.parameters(),
        lr=args.lr_head_stage1,
        weight_decay=args.weight_decay,
    )

    print(
        f"Model parameters -> Total: {total_params:,} | "
        f"Stage 1 (frozen backbone) trainable: {stage1_trainable:,} "
        f"({stage1_trainable / total_params:.2%})"
    )

    history: list[dict[str, Any]] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    best_stage = ""
    stage1_best_val_acc = -1.0
    stage2_best_val_acc: float | None = None

    start_train_time = time.perf_counter()

    def record_and_maybe_save(epoch_num: int, stage_name: str, tr_loss: float, tr_acc: float) -> None:
        nonlocal best_val_acc, best_val_loss, best_epoch, best_stage
        nonlocal stage1_best_val_acc, stage2_best_val_acc

        val_res = evaluate_loader(model, val_loader, criterion, device)
        val_loss = val_res["loss"]
        val_acc = val_res["accuracy"]

        history.append(
            {
                "epoch": epoch_num,
                "stage": stage_name,
                "train_loss": round(tr_loss, 4),
                "train_accuracy": round(tr_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": round(val_acc, 4),
            }
        )

        if stage_name == "stage1_frozen":
            stage1_best_val_acc = max(stage1_best_val_acc, val_acc)
        else:
            stage2_best_val_acc = max(stage2_best_val_acc or -1.0, val_acc)

        is_better = (val_acc > best_val_acc) or (
            abs(val_acc - best_val_acc) < 1e-12 and val_loss < best_val_loss
        )
        marker = ""
        if is_better:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch_num
            best_stage = stage_name
            marker = "  <-- NEW BEST CHECKPOINT"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "dropout": args.dropout,
                    "best_epoch": best_epoch,
                    "best_stage": best_stage,
                    "best_val_accuracy": best_val_acc,
                    "best_val_loss": best_val_loss,
                    "weights_name": "ResNet18_Weights.DEFAULT",
                    "seed": args.seed,
                },
                DEFAULT_CHECKPOINT_PATH,
            )

        print(
            f"Epoch {epoch_num:02d} [{stage_name:15s}] | "
            f"train_loss={tr_loss:.4f}, train_acc={tr_acc:.2%} | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.2%}{marker}"
        )

    # --- Stage 1 Training: Frozen Backbone ---
    print(f"\n--- Stage 1: Frozen Backbone ({args.frozen_epochs} epochs, lr={args.lr_head_stage1}) ---")
    current_epoch = 0
    for _ in range(args.frozen_epochs):
        current_epoch += 1
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        record_and_maybe_save(current_epoch, "stage1_frozen", tr_loss, tr_acc)

    # --- Stage 2 Training: Partial Fine-Tuning (Unfreeze layer4 + head) ---
    stage2_trainable = stage1_trainable
    actual_finetune_epochs = 0 if args.skip_finetune else args.finetune_epochs
    if actual_finetune_epochs > 0:
        for param in model.layer4.parameters():
            param.requires_grad = True
        _, stage2_trainable = count_parameters(model)
        print(
            f"\n--- Stage 2: Partial Fine-Tuning layer4 + fc "
            f"({actual_finetune_epochs} epochs, lr_backbone={args.lr_backbone_stage2}, "
            f"lr_head={args.lr_head_stage2}, trainable={stage2_trainable:,} / {total_params:,}) ---"
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": model.layer4.parameters(), "lr": args.lr_backbone_stage2},
                {"params": model.fc.parameters(), "lr": args.lr_head_stage2},
            ],
            weight_decay=args.weight_decay,
        )
        for _ in range(actual_finetune_epochs):
            current_epoch += 1
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            record_and_maybe_save(current_epoch, "stage2_finetune", tr_loss, tr_acc)

    total_train_seconds = time.perf_counter() - start_train_time
    print(
        f"\nTraining finished in {total_train_seconds:.1f}s. "
        f"Best validation checkpoint: Epoch {best_epoch} ({best_stage}) "
        f"with val_acc={best_val_acc:.2%}, val_loss={best_val_loss:.4f}"
    )

    # Save learning curves
    learning_curve_path = ARTIFACTS_DIR / "learning_curve.png"
    plot_learning_curves(history, best_epoch, args.frozen_epochs, learning_curve_path)

    # Step 8: Held-Out Test Evaluation (STRICTLY ONCE after all model choices are fixed)
    print("\n--- Final Held-Out Test Evaluation (evaluated ONCE using best validation checkpoint) ---")
    best_model, eval_tf, loaded_classes, _ = load_model(DEFAULT_CHECKPOINT_PATH, device=device)
    test_res = evaluate_loader(best_model, test_loader, criterion, device)

    test_targets_out = test_res["targets"]
    test_preds_out = test_res["predictions"]
    test_confs_out = test_res["confidences"]
    test_acc = test_res["accuracy"]
    test_loss = test_res["loss"]

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        test_targets_out, test_preds_out, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        test_targets_out, test_preds_out, average="weighted", zero_division=0
    )
    report_dict = classification_report(
        test_targets_out,
        test_preds_out,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        test_targets_out,
        test_preds_out,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    print(f"Held-Out Test Loss:     {test_loss:.4f}")
    print(f"Held-Out Test Accuracy: {test_acc:.2%} ({sum(a == b for a, b in zip(test_targets_out, test_preds_out))}/{len(test_targets_out)})")
    print(f"Held-Out Macro F1:      {macro_f1:.4f}")
    print("\nPer-class classification report:")
    print(report_text)

    # Confusion Matrix
    cm_path = ARTIFACTS_DIR / "confusion_matrix.png"
    cm_matrix = plot_confusion_matrix(test_targets_out, test_preds_out, cm_path)

    # Save row-level test predictions CSV
    predictions_csv_path = ARTIFACTS_DIR / "test_predictions.csv"
    rows: list[dict[str, Any]] = []
    with predictions_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["test_subset_pos", "cifar10_test_index", "actual_label", "predicted_label", "confidence", "correct"])
        for pos, (orig_idx, actual_id, pred_id, conf) in enumerate(
            zip(test_indices, test_targets_out, test_preds_out, test_confs_out)
        ):
            row = {
                "test_subset_pos": pos,
                "cifar10_test_index": int(orig_idx),
                "actual_label": CLASS_NAMES[actual_id],
                "predicted_label": CLASS_NAMES[pred_id],
                "confidence": round(float(conf), 4),
                "correct": bool(actual_id == pred_id),
            }
            rows.append(row)
            writer.writerow(
                [
                    row["test_subset_pos"],
                    row["cifar10_test_index"],
                    row["actual_label"],
                    row["predicted_label"],
                    f"{row['confidence']:.4f}",
                    row["correct"],
                ]
            )

    # Error analysis: representative mistakes & top confused class pairs
    errors = [r for r in rows if not r["correct"]]
    errors_by_conf = sorted(errors, key=lambda r: r["confidence"], reverse=True)
    correct_rows = [r for r in rows if r["correct"]]
    correct_by_conf = sorted(correct_rows, key=lambda r: r["confidence"], reverse=True)

    confused_pair_counts = Counter(
        (r["actual_label"], r["predicted_label"]) for r in errors
    ).most_common(8)

    # Run reusable inference.py on bundled sample_images/
    sample_predictions: list[dict[str, Any]] = []
    if SAMPLE_IMAGES_DIR.exists():
        for img_path in sorted(SAMPLE_IMAGES_DIR.glob("*.png")):
            res = predict_from_path(img_path, best_model, eval_tf, loaded_classes, top_k=3, device=device)
            sample_predictions.append(
                {
                    "filename": img_path.name,
                    "expected_label": img_path.stem,
                    "predicted_class": res["top_class"],
                    "confidence": round(res["top_confidence"], 4),
                    "latency_ms": res["latency_ms"],
                    "top3": [
                        {"class_name": p["class_name"], "confidence": round(p["confidence"], 4)}
                        for p in res["predictions"]
                    ],
                }
            )

    # Save training_config.json
    config_payload = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "device": str(device),
        "seed": args.seed,
        "dataset": {
            "name": "CIFAR-10",
            "source": "University of Toronto (Krizhevsky, 2009) via torchvision.datasets.CIFAR10",
            "licence": "Public academic benchmark dataset (MIT / non-commercial research & educational use)",
            "num_classes": len(CLASS_NAMES),
            "class_names": CLASS_NAMES,
            "train_size": len(train_dataset),
            "val_size": len(val_dataset),
            "test_size": len(test_dataset),
            "train_per_class": args.train_per_class,
            "val_per_class": args.val_per_class,
            "test_per_class": args.test_per_class,
        },
        "model": {
            "backbone": "resnet18",
            "pretrained_weights": "ResNet18_Weights.DEFAULT (IMAGENET1K_V1)",
            "head": f"Dropout(p={args.dropout}) -> Linear(512, 10)",
            "total_parameters": total_params,
            "stage1_trainable_parameters": stage1_trainable,
            "stage2_trainable_parameters": stage2_trainable,
        },
        "training": {
            "loss": "CrossEntropyLoss",
            "optimizer": "AdamW",
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "frozen_epochs": args.frozen_epochs,
            "finetune_epochs": actual_finetune_epochs,
            "lr_head_stage1": args.lr_head_stage1,
            "lr_backbone_stage2": args.lr_backbone_stage2,
            "lr_head_stage2": args.lr_head_stage2,
            "total_training_seconds": round(total_train_seconds, 2),
        },
    }
    (ARTIFACTS_DIR / "training_config.json").write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )

    # Save metrics_summary.json
    per_class_metrics = {
        cls_name: {
            "precision": round(float(report_dict[cls_name]["precision"]), 4),
            "recall": round(float(report_dict[cls_name]["recall"]), 4),
            "f1_score": round(float(report_dict[cls_name]["f1-score"]), 4),
            "support": int(report_dict[cls_name]["support"]),
        }
        for cls_name in CLASS_NAMES
    }

    metrics_payload = {
        "baseline_validation": {
            "strategy": "majority_class (DummyClassifier)",
            "accuracy": round(baseline_val_acc, 4),
            "macro_f1": round(float(baseline_macro_f1), 4),
        },
        "stage_comparison_validation": {
            "stage1_frozen_best_val_accuracy": round(stage1_best_val_acc, 4),
            "stage2_finetune_best_val_accuracy": round(stage2_best_val_acc, 4) if stage2_best_val_acc is not None else None,
        },
        "best_checkpoint": {
            "path": str(DEFAULT_CHECKPOINT_PATH.relative_to(PROJECT_ROOT)),
            "epoch": best_epoch,
            "stage": best_stage,
            "val_accuracy": round(best_val_acc, 4),
            "val_loss": round(best_val_loss, 4),
        },
        "history": history,
        "held_out_test": {
            "evaluated_once": True,
            "num_samples": len(test_targets_out),
            "num_correct": len(correct_rows),
            "num_errors": len(errors),
            "loss": round(test_loss, 4),
            "accuracy": round(test_acc, 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_precision": round(float(weighted_p), 4),
            "weighted_recall": round(float(weighted_r), 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "per_class": per_class_metrics,
            "confusion_matrix": cm_matrix.tolist(),
            "top_confused_pairs": [
                {"actual": pair[0], "predicted": pair[1], "count": count}
                for pair, count in confused_pair_counts
            ],
            "representative_errors": errors_by_conf[:10],
            "representative_correct": correct_by_conf[:5],
        },
        "sample_image_predictions": sample_predictions,
    }
    (ARTIFACTS_DIR / "metrics_summary.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    print("\nSaved artifacts:")
    print(f"  - Checkpoint:        {DEFAULT_CHECKPOINT_PATH}")
    print(f"  - Learning curve:    {learning_curve_path}")
    print(f"  - Confusion matrix:  {cm_path}")
    print(f"  - Test predictions:  {predictions_csv_path}")
    print(f"  - Training config:   {ARTIFACTS_DIR / 'training_config.json'}")
    print(f"  - Metrics summary:   {ARTIFACTS_DIR / 'metrics_summary.json'}")


if __name__ == "__main__":
    main()
