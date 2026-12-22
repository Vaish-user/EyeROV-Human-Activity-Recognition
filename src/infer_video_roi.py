"""End-to-end person-focused video inference pipeline (NanoDet + MobileNetV2 + smoothing).

Pipeline per frame:
  1. Detect primary person with OpenCV Zoo NanoDet ONNX (Apache License 2.0, CPU).
  2. Crop full-body ROI with vertical/horizontal padding (preserving head & feet)
     and pad symmetrically to a square canvas (preserving aspect ratio).
  3. Classify ROI with MobileNetV2 (`standing` vs `walking`).
  4. Apply rolling majority-vote smoothing over the last N frames.
  5. Overlay bbox, smoothed label/confidence, raw label, vote ratio, and complete-pipeline FPS.

Usage:
    python src/infer_video_roi.py --input video.mp4 --output results_exp2/demo_out.mp4
    python src/infer_video_roi.py --input 0 --output results_exp2/webcam_out.mp4
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, deque
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from person_detector import NanoDetPersonDetector, crop_person_with_padding
from utils import (
    DEFAULT_IMAGE_SIZE,
    build_mobilenetv2,
    ensure_dir,
    get_device,
    get_transforms,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Person-ROI video inference pipeline.")
    parser.add_argument("--input", required=True, help="Input video path or '0' for webcam.")
    parser.add_argument("--output", default="results_exp2/demo_roi_output.mp4")
    parser.add_argument("--weights", type=Path, default=Path("models_exp2/best.pt"))
    parser.add_argument("--detector-onnx", type=Path, default=Path("models/detector/object_detection_nanodet_2022nov.onnx"))
    parser.add_argument("--det-threshold", type=float, default=0.35)
    parser.add_argument("--smooth-window", type=int, default=12)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--analysis-prefix", type=str, default="")
    parser.add_argument("--transition-frame", type=int, default=-1)
    return parser.parse_args()


def load_classifier(weights_path: Path, device: torch.device) -> Tuple[torch.nn.Module, List[str], int]:
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    class_names: List[str] = ckpt.get("class_names", ["standing", "walking"])
    image_size: int = int(ckpt.get("image_size", DEFAULT_IMAGE_SIZE))
    model = build_mobilenetv2(num_classes=len(class_names), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, class_names, image_size


def count_flips(seq: List[int]) -> int:
    return sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])


def draw_annotated(
    frame: np.ndarray,
    box: Tuple[int, int, int, int] | None,
    det_conf: float,
    label: str,
    conf: float,
    raw_label: str,
    raw_conf: float,
    vote_ratio: str,
    fps_proc: float,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    if label == "walking":
        color = (46, 204, 113)
    elif label == "standing":
        color = (255, 165, 0)
    else:
        color = (160, 160, 160)

    if box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        tag = f"{label.upper()} {conf * 100:.0f}% (det {det_conf:.2f})"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 8, y1)
        cv2.rectangle(out, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
        cv2.putText(out, tag, (x1 + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2, cv2.LINE_AA)

    banner_h = max(56, int(h * 0.13))
    ov = out.copy()
    cv2.rectangle(ov, (0, 0), (w, banner_h), (18, 18, 18), -1)
    cv2.addWeighted(ov, 0.72, out, 0.28, 0, out)
    cv2.putText(out, f"{label.upper()}  {conf * 100:.1f}%", (12, int(banner_h * 0.47)), cv2.FONT_HERSHEY_SIMPLEX, 0.78, color, 2, cv2.LINE_AA)
    cv2.putText(
        out,
        f"raw: {raw_label} ({raw_conf * 100:.0f}%) | vote: {vote_ratio} | full pipeline: {fps_proc:.1f} FPS",
        (12, int(banner_h * 0.83)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
    return out


def save_timeline_plot(
    idxs: List[int],
    raw_preds: List[int],
    smooth_preds: List[int],
    walk_probs: List[float],
    class_names: List[str],
    window: int,
    fps: float,
    transition_frame: int,
    out_path: Path,
) -> None:
    times = [i / fps for i in idxs]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    ax1.plot(times, walk_probs, color="#2980b9", linewidth=1.3, label="P(walking) per frame (person ROI)")
    ax1.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Threshold (0.50)")
    if transition_frame > 0:
        ax1.axvline(transition_frame / fps, color="#e74c3c", linestyle=":", linewidth=1.8, label=f"Transition (~{transition_frame / fps:.1f}s)")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_ylabel("P(walking)")
    ax1.set_title("NanoDet Person-ROI + MobileNetV2: Raw vs Majority-Vote Smoothed")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8)

    ax2.step(times, raw_preds, where="post", color="#e67e22", alpha=0.65, linewidth=1.2, label=f"Raw (flips={count_flips(raw_preds)})")
    ax2.step(times, smooth_preds, where="post", color="#27ae60", linewidth=2.2, label=f"Smoothed N={window} (flips={count_flips(smooth_preds)})")
    if transition_frame > 0:
        ax2.axvline(transition_frame / fps, color="#e74c3c", linestyle=":", linewidth=1.8)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels([c.capitalize() for c in class_names])
    ax2.set_ylim(-0.2, 1.2)
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylabel("Predicted Class")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = get_device()
    detector = NanoDetPersonDetector(model_path=args.detector_onnx, score_threshold=args.det_threshold)
    model, class_names, image_size = load_classifier(args.weights, device)
    _, eval_tf = get_transforms(image_size)
    walk_idx = class_names.index("walking") if "walking" in class_names else 1

    src: int | str = int(args.input) if args.input.isdigit() else args.input
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = Path(args.output)
    ensure_dir(out_path.parent)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    pred_hist: Deque[int] = deque(maxlen=max(1, args.smooth_window))
    prob_hist: Deque[np.ndarray] = deque(maxlen=max(1, args.smooth_window))

    frame_idxs: List[int] = []
    raw_preds: List[int] = []
    smooth_preds: List[int] = []
    walk_probs: List[float] = []
    det_times_ms: List[float] = []
    cls_times_ms: List[float] = []
    rows: List[Dict[str, object]] = []
    detected_frames = 0
    raw_counts: Counter = Counter()
    smooth_counts: Counter = Counter()

    idx = 0
    t_all = time.perf_counter()

    try:
        with torch.no_grad():
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                td0 = time.perf_counter()
                box, det_conf = detector.detect_primary_person(frame)
                td1 = time.perf_counter()
                det_times_ms.append((td1 - td0) * 1000.0)

                if box is not None:
                    detected_frames += 1
                    roi_bgr = crop_person_with_padding(frame, box, pad_x_frac=0.14, pad_y_frac=0.10)
                    tc0 = time.perf_counter()
                    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
                    x = eval_tf(Image.fromarray(roi_rgb)).unsqueeze(0).to(device)
                    probs = torch.softmax(model(x), dim=1).squeeze(0).cpu().numpy()
                    tc1 = time.perf_counter()
                    cls_times_ms.append((tc1 - tc0) * 1000.0)

                    raw_idx = int(np.argmax(probs))
                    raw_conf = float(probs[raw_idx])
                    raw_label = class_names[raw_idx]
                    pred_hist.append(raw_idx)
                    prob_hist.append(probs)
                    vc = Counter(pred_hist)
                    sm_idx, sm_votes = vc.most_common(1)[0]
                    sm_label = class_names[sm_idx]
                    sm_conf = float(np.mean(np.stack(list(prob_hist), axis=0), axis=0)[sm_idx])
                    vote_str = f"{sm_votes}/{len(pred_hist)}"

                    frame_idxs.append(idx)
                    raw_preds.append(raw_idx)
                    smooth_preds.append(sm_idx)
                    walk_probs.append(float(probs[walk_idx]))
                    raw_counts[raw_label] += 1
                    smooth_counts[sm_label] += 1
                else:
                    raw_label, raw_conf = "no_person", 0.0
                    sm_label, sm_conf = "no_person", 0.0
                    vote_str = f"0/{len(pred_hist)}"

                idx += 1
                elapsed = max(1e-6, time.perf_counter() - t_all)
                fps_now = idx / elapsed
                annotated = draw_annotated(frame, box, det_conf, sm_label, sm_conf, raw_label, raw_conf, vote_str, fps_now)
                writer.write(annotated)

                rows.append(
                    {
                        "frame": idx - 1,
                        "time_sec": round((idx - 1) / fps, 3),
                        "person_detected": box is not None,
                        "det_conf": round(det_conf, 3),
                        "prob_walking": round(walk_probs[-1], 4) if (box is not None and walk_probs) else "",
                        "raw_label": raw_label,
                        "raw_conf": round(raw_conf, 4),
                        "smooth_label": sm_label,
                        "smooth_conf": round(sm_conf, 4),
                        "vote_ratio": vote_str,
                    }
                )

                if args.display:
                    cv2.imshow("EyeROV ROI Activity Classifier", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if args.max_frames > 0 and idx >= args.max_frames:
                    break
    finally:
        cap.release()
        writer.release()
        if args.display:
            cv2.destroyAllWindows()

    total_sec = max(1e-6, time.perf_counter() - t_all)
    r_flips = count_flips(raw_preds)
    s_flips = count_flips(smooth_preds)
    red_pct = (100.0 * (r_flips - s_flips) / r_flips) if r_flips > 0 else 0.0

    summary = {
        "input": str(args.input),
        "output": str(out_path),
        "weights": str(args.weights),
        "detector": str(args.detector_onnx),
        "frames_total": idx,
        "frames_person_detected": detected_frames,
        "detection_rate_pct": round(100.0 * detected_frames / max(1, idx), 1),
        "processing_seconds": round(total_sec, 2),
        "full_pipeline_fps": round(idx / total_sec, 2),
        "avg_detector_ms": round(float(np.mean(det_times_ms)), 2) if det_times_ms else 0.0,
        "avg_classifier_ms": round(float(np.mean(cls_times_ms)), 2) if cls_times_ms else 0.0,
        "smooth_window": args.smooth_window,
        "raw_counts": dict(raw_counts),
        "smooth_counts": dict(smooth_counts),
        "raw_flips": r_flips,
        "smooth_flips": s_flips,
        "flip_reduction_pct": round(red_pct, 1),
        "theoretical_majority_delay_frames": (args.smooth_window // 2) + 1,
        "theoretical_majority_delay_sec": round(((args.smooth_window // 2) + 1) / fps, 3),
    }

    print(f"[DONE] {idx} frames in {total_sec:.2f}s | Full pipeline: {summary['full_pipeline_fps']:.2f} FPS")
    print(f"[INFO] Detection rate: {detected_frames}/{idx} ({summary['detection_rate_pct']}%) | det={summary['avg_detector_ms']} ms | cls={summary['avg_classifier_ms']} ms")
    print(f"[INFO] Raw counts: {dict(raw_counts)} flips={r_flips} | Smoothed(N={args.smooth_window}): {dict(smooth_counts)} flips={s_flips} ({red_pct:.1f}% reduction)")
    print(f"[OK] Saved {out_path}")

    if args.analysis_prefix and rows:
        prefix = Path(args.analysis_prefix)
        ensure_dir(prefix.parent)
        with Path(f"{prefix}.csv").open("w", newline="", encoding="utf-8") as f:
            wcsv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wcsv.writeheader()
            wcsv.writerows(rows)
        Path(f"{prefix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if frame_idxs:
            save_timeline_plot(
                frame_idxs, raw_preds, smooth_preds, walk_probs, class_names,
                args.smooth_window, fps, args.transition_frame, Path(f"{prefix}.png"),
            )
        print(f"[OK] Saved analysis under {prefix}.{{csv,json,png}}")


if __name__ == "__main__":
    main()
