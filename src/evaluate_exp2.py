"""Evaluate Experiment 2 on both `val` and untouched `test`, and compare Phase 1 vs Phase 2 vs Experiment 1."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from utils import DEFAULT_IMAGE_SIZE, build_mobilenetv2, ensure_dir, get_device, get_transforms, load_image_folder


def eval_split(weights: Path, split_dir: Path, device: torch.device) -> Dict[str, object]:
    ckpt = torch.load(weights, map_location=device, weights_only=False)
    classes = ckpt.get("class_names", ["standing", "walking"])
    img_sz = int(ckpt.get("image_size", DEFAULT_IMAGE_SIZE))
    model = build_mobilenetv2(num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _, tf = get_transforms(img_sz)
    ds = load_image_folder(split_dir, transform=tf)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    crit = nn.CrossEntropyLoss()

    loss_sum, total = 0.0, 0
    yt, yp, confs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += crit(logits, y).item() * y.size(0)
            total += y.size(0)
            probs = torch.softmax(logits, dim=1)
            c, p = probs.max(dim=1)
            yt.extend(y.cpu().tolist())
            yp.extend(p.cpu().tolist())
            confs.extend(c.cpu().tolist())

    yt_arr, yp_arr = np.array(yt), np.array(yp)
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(yt_arr, yp_arr):
        cm[int(t), int(p)] += 1
    acc = float((yt_arr == yp_arr).mean())
    per_cls = {}
    for i, name in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        p_i = tp / (tp + fp) if (tp + fp) else 0.0
        r_i = tp / (tp + fn) if (tp + fn) else 0.0
        f1_i = 2 * p_i * r_i / (p_i + r_i) if (p_i + r_i) else 0.0
        per_cls[name] = {
            "precision": round(p_i, 4),
            "recall": round(r_i, 4),
            "f1": round(f1_i, 4),
            "support": int(cm[i, :].sum()),
        }
    return {
        "weights": str(weights),
        "epoch": int(ckpt.get("epoch", -1)),
        "phase": int(ckpt.get("phase", -1)),
        "samples": int(total),
        "loss": round(loss_sum / max(1, total), 4),
        "accuracy": round(acc, 4),
        "precision_macro": round(float(np.mean([v["precision"] for v in per_cls.values()])), 4),
        "recall_macro": round(float(np.mean([v["recall"] for v in per_cls.values()])), 4),
        "f1_macro": round(float(np.mean([v["f1"] for v in per_cls.values()])), 4),
        "per_class": per_cls,
        "confusion_matrix": cm.tolist(),
        "class_names": classes,
        "samples_detail": [
            {"path": p, "true": classes[t], "pred": classes[pr], "conf": round(c, 4)}
            for (p, _), t, pr, c in zip(ds.samples, yt, yp, confs)
        ],
    }


def save_cm(cm_list, classes, title, out_path: Path) -> None:
    cm = np.array(cm_list)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=[c.capitalize() for c in classes],
        yticklabels=[c.capitalize() for c in classes],
        xlabel="Predicted Label",
        ylabel="True Label",
        title=title,
    )
    thresh = cm.max() / 2.0
    row_sums = cm.sum(axis=1, keepdims=True)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = 100.0 * cm[i, j] / row_sums[i, 0] if row_sums[i, 0] else 0.0
            ax.text(j, i, f"{cm[i,j]}\n({pct:.1f}%)", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_errors(res: Dict[str, object], err_dir: Path, grid_path: Path, max_n: int = 8) -> List[Dict[str, object]]:
    if err_dir.exists():
        shutil.rmtree(err_dir)
    err_dir.mkdir(parents=True, exist_ok=True)
    wrong = [s for s in res["samples_detail"] if s["true"] != s["pred"]]
    wrong.sort(key=lambda s: s["conf"], reverse=True)
    chosen = wrong[:max_n]
    saved = []
    for i, rec in enumerate(chosen, start=1):
        img = Image.open(rec["path"]).convert("RGB")
        canvas = Image.new("RGB", (img.width, img.height + 30), (20, 20, 20))
        canvas.paste(img, (0, 30))
        ImageDraw.Draw(canvas).text((6, 8), f"T:{rec['true']} P:{rec['pred']} ({rec['conf']*100:.1f}%)", fill=(255, 215, 110))
        out_f = err_dir / f"err_{i:02d}_{Path(rec['path']).stem}.jpg"
        canvas.save(out_f, quality=92)
        saved.append({**rec, "saved_path": str(out_f)})
    if saved:
        cols = min(4, len(saved))
        rows = math.ceil(len(saved) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3.0))
        for ax in np.array(axes).reshape(-1):
            ax.axis("off")
        for ax, rec in zip(np.array(axes).reshape(-1), saved):
            ax.imshow(Image.open(rec["saved_path"]).convert("RGB"))
            ax.set_title(f"{Path(rec['path']).stem[-14:]}\nT:{rec['true']} P:{rec['pred']} ({rec['conf']*100:.1f}%)", fontsize=7.5)
        fig.suptitle(f"Misclassified Examples ({len(wrong)} total errors)", fontsize=11, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(grid_path, dpi=140)
        plt.close(fig)
    return saved


def main() -> None:
    device = get_device()
    out = ensure_dir("results_exp2")
    p1_val = eval_split(Path("models_exp2/phase1_best.pt"), Path("data_polar/val"), device)
    p2_val = eval_split(Path("models_exp2/phase2_best.pt"), Path("data_polar/val"), device)
    best_test = eval_split(Path("models_exp2/best.pt"), Path("data_polar/test"), device)

    save_cm(p1_val["confusion_matrix"], p1_val["class_names"], f"Exp2 Phase 1 (Frozen) Val (Ep {p1_val['epoch']})", out / "confusion_matrix_phase1_val.png")
    save_cm(p2_val["confusion_matrix"], p2_val["class_names"], f"Exp2 Phase 2 (Fine-Tuned) Val (Ep {p2_val['epoch']})", out / "confusion_matrix_val.png")
    save_cm(best_test["confusion_matrix"], best_test["class_names"], f"Exp2 Best (Phase {best_test['phase']} Ep {best_test['epoch']}) Held-Out Test", out / "confusion_matrix_test.png")

    val_errs = save_errors(p2_val, out / "errors_val", out / "errors_grid_val.png")
    test_errs = save_errors(best_test, out / "errors_test", out / "errors_grid_test.png")

    # Strip verbose per-sample list for compact summary JSON
    def compact(d):
        return {k: v for k, v in d.items() if k != "samples_detail"}

    summary = {
        "exp2_phase1_val": compact(p1_val),
        "exp2_phase2_val": compact(p2_val),
        "exp2_best_test": compact(best_test),
        "exp2_val_saved_errors": val_errs,
        "exp2_test_saved_errors": test_errs,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Bar chart: Exp 1 Baseline vs Exp 2 Phase 1 vs Exp 2 Phase 2 (Val) vs Exp 2 Held-Out Test
    labels = ["Exp 1\nBaseline\n(Mixkit Val)", "Exp 2\nPhase 1 Frozen\n(POLAR Val)", "Exp 2\nPhase 2 FT\n(POLAR Val)", "Exp 2\nBest Model\n(POLAR Test)"]
    accs = [0.2292, p1_val["accuracy"], p2_val["accuracy"], best_test["accuracy"]]
    f1s = [0.2207, p1_val["f1_macro"], p2_val["f1_macro"], best_test["f1_macro"]]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    b1 = ax.bar(x - w / 2, accs, w, label="Accuracy", color="#2980b9")
    b2 = ax.bar(x + w / 2, f1s, w, label="Macro F1", color="#27ae60")
    ax.axhline(0.5, color="#e74c3c", linestyle="--", linewidth=1.2, label="Random / Majority baseline (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Experiment 1 vs Experiment 2 (MobileNetV2 Standing vs Walking)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out / "exp1_vs_exp2.png", dpi=150)
    plt.close(fig)

    print("=== EXPERIMENT 2 RESULTS ===")
    for name, d in [("Phase 1 Val (frozen)", p1_val), ("Phase 2 Val (fine-tuned)", p2_val), ("Best Model TEST (unseen)", best_test)]:
        print(f"\n[{name}] Ep {d['epoch']} | n={d['samples']} | loss={d['loss']:.4f} | acc={d['accuracy']:.4f} | prec={d['precision_macro']:.4f} | rec={d['recall_macro']:.4f} | F1={d['f1_macro']:.4f}")
        print("  per-class:", d["per_class"])
        print("  CM:", d["confusion_matrix"])
    print(f"\n[OK] Saved evaluation artifacts under {out}")


if __name__ == "__main__":
    main()
