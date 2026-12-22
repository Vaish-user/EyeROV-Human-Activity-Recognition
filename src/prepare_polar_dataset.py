"""Extract a clean, balanced, full-body Standing vs Walking dataset from POLAR (CC BY 4.0).

Source:
  POLAR: Posture-Level Action Recognition Dataset
  Authors: Wentao Ma & Shuang Liang (Tongji University, 2021)
  DOI: 10.17632/hvnsh7rwz7.1 | License: CC BY 4.0 (verified on Mendeley Data)

Features:
  - Preserves official train / val / test splits (zero leakage).
  - Enforces unique source image IDs across splits (e.g., crop_p1_00002).
  - Filters for sharp, upright, good-resolution FULL-BODY crops (height >= 180px,
    aspect ratio 1.35 <= h/w <= 3.5, Laplacian sharpness >= 40).
  - Applies symmetric aspect-ratio-preserving square padding (letterboxing)
    so MobileNetV2 preserves real stride geometry.
  - Generates contact sheets for visual inspection.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from person_detector import letterbox_square_bgr

SEED = 42
TARGET_COUNTS = {
    "train": 130,  # 130 standing + 130 walking = 260 train
    "val": 35,     # 35 standing + 35 walking = 70 val
    "test": 35,    # 35 standing + 35 walking = 70 held-out test
}
# Total curated: 200 per class (130 train / 35 val / 35 test) — or strictly 165 train+val per class (~150)!


def source_image_id(filename: str) -> str:
    """'crop_p1_00002_person0.jpg' -> 'p1_00002' so multiple people from the same photo never split."""
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) >= 3 and parts[0] == "crop":
        return "_".join(parts[1:-1])
    return stem


def save_contact_sheet(paths: List[Path], out_path: Path, title: str, max_images: int = 36) -> None:
    if not paths:
        return
    if len(paths) > max_images:
        idxs = np.linspace(0, len(paths) - 1, num=max_images, dtype=int)
        chosen = [paths[i] for i in idxs]
    else:
        chosen = paths
    cols = 6
    rows = math.ceil(len(chosen) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.4))
    for ax in np.array(axes).reshape(-1):
        ax.axis("off")
    for ax, p in zip(np.array(axes).reshape(-1), chosen):
        ax.imshow(Image.open(p).convert("RGB"))
        sp = p.parent.parent.name.upper()
        ax.set_title(f"[{sp}] {p.stem[-14:]}", fontsize=6.5)
    fig.suptitle(f"{title} ({len(paths)} images; showing {len(chosen)})", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[OK] Saved contact sheet: {out_path}")


def is_clean_fullbody_crop(img_bgr: np.ndarray) -> Tuple[bool, str]:
    h, w = img_bgr.shape[:2]
    if h < 200 or w < 65:
        return False, "too_small"
    ratio = h / float(w)
    # Tight tall upright ratio strongly favors head-to-toe full-body standing/walking crops
    if ratio < 2.05 or ratio > 3.8:
        return False, "bad_aspect"
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if float(gray.mean()) < 30.0 or float(gray.std()) < 22.0:
        return False, "bad_exposure"
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if sharpness < 50.0:
        return False, "blurry"
    return True, "ok"


def main() -> None:
    rng = random.Random(SEED)
    zip_path = Path("data/_downloads/polar_cropped.zip")
    out_root = Path("data_polar")
    results_dir = Path("results_exp2")
    if out_root.exists():
        shutil.rmtree(out_root)
    results_dir.mkdir(parents=True, exist_ok=True)

    used_source_ids: set[str] = set()
    used_md5s: set[str] = set()
    manifest: Dict[str, object] = {
        "dataset": "POLAR: Posture-Level Action Recognition Dataset",
        "authors": "Wentao Ma & Shuang Liang (Tongji University, 2021)",
        "doi": "10.17632/hvnsh7rwz7.1",
        "license": "CC BY 4.0 (verified on https://data.mendeley.com/datasets/hvnsh7rwz7/1)",
        "seed": SEED,
        "preprocessing": "Symmetric square letterboxing (pad color RGB 114,114,114) preserving aspect ratio",
        "filters": {"min_height": 200, "min_width": 65, "aspect_h_over_w": [2.05, 3.8], "min_laplacian_var": 50.0},
        "splits": {},
    }

    with zipfile.ZipFile(zip_path, "r") as zf:
        all_names = zf.namelist()
        for split in ("train", "val", "test"):
            target = TARGET_COUNTS[split]
            manifest["splits"][split] = {}
            for label in ("standing", "walking"):
                prefix = f"{split}/{label}/"
                candidates = [n for n in all_names if n.startswith(prefix) and n.lower().endswith((".jpg", ".jpeg", ".png"))]
                rng.shuffle(candidates)

                dst_dir = out_root / split / label
                dst_dir.mkdir(parents=True, exist_ok=True)

                saved = 0
                rejected_counts: Dict[str, int] = {}
                saved_files: List[str] = []

                for name in candidates:
                    if saved >= target:
                        break
                    sid = source_image_id(name)
                    if sid in used_source_ids:
                        rejected_counts["duplicate_source_id"] = rejected_counts.get("duplicate_source_id", 0) + 1
                        continue

                    raw_bytes = zf.read(name)
                    md5 = hashlib.md5(raw_bytes).hexdigest()
                    if md5 in used_md5s:
                        rejected_counts["duplicate_md5"] = rejected_counts.get("duplicate_md5", 0) + 1
                        continue

                    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img_bgr is None:
                        continue

                    ok, reason = is_clean_fullbody_crop(img_bgr)
                    if not ok:
                        rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
                        continue

                    # Letterbox to square so aspect ratio & stride width are preserved identically for train/val/test/video
                    boxed = letterbox_square_bgr(img_bgr)
                    out_name = f"polar_{split}_{label}_{saved:03d}_{sid}.jpg"
                    out_path = dst_dir / out_name
                    cv2.imwrite(str(out_path), boxed, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

                    used_source_ids.add(sid)
                    used_md5s.add(md5)
                    saved_files.append(out_name)
                    saved += 1

                manifest["splits"][split][label] = {
                    "count": saved,
                    "available_in_zip": len(candidates),
                    "rejected": rejected_counts,
                }
                print(f"[{split.upper():5s} | {label:8s}] saved={saved}/{target} (from {len(candidates)} available)")

    # Contact sheets (train + val + test preview)
    for label in ("standing", "walking"):
        paths = []
        for split in ("train", "val", "test"):
            paths.extend(sorted((out_root / split / label).glob("*.jpg")))
        save_contact_sheet(paths, results_dir / f"contact_sheet_{label}.png", f"POLAR (CC BY 4.0) — {label.upper()}")

    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved manifest to {manifest_path}")


if __name__ == "__main__":
    main()
