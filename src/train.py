"""Two-phase transfer learning with MobileNetV2 for Standing vs Walking classification.

Phase 1: Freeze backbone and train the new 2-class classification head.
Phase 2: Unfreeze the last few inverted-residual blocks and fine-tune at a low LR.

Usage:
    python src/train.py --data-dir data --epochs-phase1 6 --epochs-phase2 14
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from utils import (
    CLASS_NAMES,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    build_mobilenetv2,
    count_trainable_parameters,
    ensure_dir,
    get_device,
    get_transforms,
    load_image_folder,
    seed_everything,
    set_backbone_trainable,
)


def create_dataloaders(
    data_dir: Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """Build train and validation DataLoaders with consistent class indexing."""
    train_tf, eval_tf = get_transforms(image_size)
    train_ds = load_image_folder(data_dir / "train", transform=train_tf)
    val_ds = load_image_folder(data_dir / "val", transform=eval_tf)

    if train_ds.classes != CLASS_NAMES:
        print(f"[WARN] Expected classes {CLASS_NAMES}, found {train_ds.classes}. Using {train_ds.classes}.")
    if train_ds.class_to_idx != val_ds.class_to_idx:
        raise ValueError(f"Class mapping mismatch: train={train_ds.class_to_idx}, val={val_ds.class_to_idx}")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, val_loader, train_ds.classes


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, float]:
    """Run one training or validation epoch. Returns (avg_loss, accuracy)."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

    avg_loss = running_loss / max(1, total)
    accuracy = correct / max(1, total)
    return avg_loss, accuracy


def plot_curves(history: List[Dict[str, float]], phase1_end_epoch: int, output_path: Path) -> None:
    """Plot training and validation loss and accuracy curves."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_acc"] for h in history]
    val_acc = [h["val_acc"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(epochs, train_loss, marker="o", label="Train Loss", linewidth=2)
    ax1.plot(epochs, val_loss, marker="s", label="Val Loss", linewidth=2)
    ax1.axvline(phase1_end_epoch + 0.5, color="gray", linestyle="--", label="Start Fine-tuning (Phase 2)")
    ax1.set_title("Cross-Entropy Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, train_acc, marker="o", label="Train Acc", linewidth=2)
    ax2.plot(epochs, val_acc, marker="s", label="Val Acc", linewidth=2)
    ax2.axvline(phase1_end_epoch + 0.5, color="gray", linestyle="--", label="Start Fine-tuning (Phase 2)")
    ax2.set_title("Classification Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle("MobileNetV2 Two-Phase Training Curves (Standing vs Walking)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved training curves to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 for Standing vs Walking.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0, help="Keep 0 on Windows CPU for simplicity/stability.")
    parser.add_argument("--epochs-phase1", type=int, default=6, help="Head-only warmup epochs.")
    parser.add_argument("--epochs-phase2", type=int, default=14, help="Fine-tuning epochs.")
    parser.add_argument("--lr-phase1", type=float, default=1e-3)
    parser.add_argument("--lr-phase2", type=float, default=1e-4)
    parser.add_argument("--unfreeze-blocks", type=int, default=4, help="Number of final backbone blocks to unfreeze in Phase 2.")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Optional CrossEntropy label smoothing.")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience on validation loss.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = get_device()
    print(f"[INFO] Using device: {device} | seed={args.seed}")

    ensure_dir(args.models_dir)
    ensure_dir(args.results_dir)

    train_loader, val_loader, class_names = create_dataloaders(
        args.data_dir, args.image_size, args.batch_size, args.num_workers
    )
    print(
        f"[INFO] Dataset loaded | classes={class_names} | "
        f"train={len(train_loader.dataset)} images | val={len(val_loader.dataset)} images"
    )

    model = build_mobilenetv2(num_classes=len(class_names), pretrained=True, dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_val_acc = 0.0
    best_phase = 1
    best_path = args.models_dir / "best.pt"
    p1_best_path = args.models_dir / "phase1_best.pt"
    p2_best_path = args.models_dir / "phase2_best.pt"
    p1_best_loss = float("inf")
    p2_best_loss = float("inf")
    global_epoch = 0
    t_start = time.time()

    # ---------------- Phase 1: Frozen backbone, train head ----------------
    set_backbone_trainable(model, trainable_blocks=0)
    trainable, total = count_trainable_parameters(model)
    print(f"\n=== Phase 1: Head-only training ({args.epochs_phase1} epochs, lr={args.lr_phase1}) ===")
    print(f"[INFO] Trainable params: {trainable:,} / {total:,}")

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr_phase1,
        weight_decay=args.weight_decay,
    )

    for ep in range(1, args.epochs_phase1 + 1):
        global_epoch += 1
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        history.append(
            {
                "epoch": global_epoch,
                "phase": 1,
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
            }
        )
        marker = ""
        ckpt_payload = {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "image_size": args.image_size,
            "epoch": global_epoch,
            "phase": 1,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "seed": args.seed,
            "dropout": args.dropout,
        }
        if val_loss < p1_best_loss:
            p1_best_loss = val_loss
            torch.save(ckpt_payload, p1_best_path)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = global_epoch
            best_phase = 1
            torch.save(ckpt_payload, best_path)
            marker = " *BEST*"
        print(
            f"[P1 Ep {ep:02d}/{args.epochs_phase1:02d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}{marker}"
        )

    phase1_end_epoch = global_epoch

    # ---------------- Phase 2: Fine-tune last N backbone blocks ----------------
    set_backbone_trainable(model, trainable_blocks=args.unfreeze_blocks)
    trainable, total = count_trainable_parameters(model)
    print(
        f"\n=== Phase 2: Fine-tuning last {args.unfreeze_blocks} blocks "
        f"(up to {args.epochs_phase2} epochs, lr={args.lr_phase2}, patience={args.patience}) ==="
    )
    print(f"[INFO] Trainable params: {trainable:,} / {total:,}")

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr_phase2,
        weight_decay=args.weight_decay,
    )

    epochs_without_improve = 0
    for ep in range(1, args.epochs_phase2 + 1):
        global_epoch += 1
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        history.append(
            {
                "epoch": global_epoch,
                "phase": 2,
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
            }
        )
        marker = ""
        ckpt_payload = {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "image_size": args.image_size,
            "epoch": global_epoch,
            "phase": 2,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "seed": args.seed,
            "dropout": args.dropout,
        }
        if val_loss < p2_best_loss:
            p2_best_loss = val_loss
            torch.save(ckpt_payload, p2_best_path)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = global_epoch
            best_phase = 2
            epochs_without_improve = 0
            torch.save(ckpt_payload, best_path)
            marker = " *BEST*"
        else:
            epochs_without_improve += 1

        print(
            f"[P2 Ep {ep:02d}/{args.epochs_phase2:02d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}{marker}"
        )

        if epochs_without_improve >= args.patience:
            print(f"[INFO] Early stopping triggered after {args.patience} epochs without val_loss improvement.")
            break

    elapsed = time.time() - t_start
    print(
        f"\n[DONE] Training finished in {elapsed:.1f}s | "
        f"Best checkpoint: epoch {best_epoch} (Phase {best_phase}), "
        f"val_loss={best_val_loss:.4f}, val_acc={best_val_acc:.4f}"
    )
    print(f"[OK] Saved best model weights to {best_path}")

    summary = {
        "device": str(device),
        "elapsed_seconds": round(elapsed, 2),
        "seed": args.seed,
        "class_names": class_names,
        "train_images": len(train_loader.dataset),
        "val_images": len(val_loader.dataset),
        "phase1_epochs": args.epochs_phase1,
        "phase2_max_epochs": args.epochs_phase2,
        "lr_phase1": args.lr_phase1,
        "lr_phase2": args.lr_phase2,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "label_smoothing": args.label_smoothing,
        "unfreeze_blocks": args.unfreeze_blocks,
        "best_epoch": best_epoch,
        "best_phase": best_phase,
        "best_val_loss": round(best_val_loss, 5),
        "best_val_acc": round(best_val_acc, 5),
        "phase1_best_val_loss": round(p1_best_loss, 5),
        "phase2_best_val_loss": round(p2_best_loss, 5),
        "history": history,
    }
    history_path = args.results_dir / "history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved training history to {history_path}")

    plot_curves(history, phase1_end_epoch, args.results_dir / "curves.png")


if __name__ == "__main__":
    main()
