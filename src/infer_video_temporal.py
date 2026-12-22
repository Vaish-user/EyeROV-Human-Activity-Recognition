"""Experimental temporal inference pipeline combining MobileNetV2 with camera-compensated
dense optical flow (Farneback) and rolling majority-vote smoothing.

Does NOT modify or retrain the existing MobileNetV2 model or overwrite existing scripts.

How it works per frame:
  1. Detect primary person with Apache-2.0 NanoDet ONNX (same as baseline pipeline).
  2. Compute Farneback dense optical flow on a downscaled grayscale frame (fast CPU).
  3. Estimate global camera motion via the MEDIAN flow outside the padded person ROI
     and subtract it from flow inside the ROI (camera-motion compensation).
  4. Extract scale-normalized motion cues (normalized by bbox height `bh`):
       - lower_body_p75: 75th percentile relative flow magnitude in lower half (legs/feet)
       - full_body_p75:  75th percentile relative flow magnitude in inset full box
       - box_center_spd: bbox center shift per frame (when detection is stable)
     When feet are cropped (close-up where bbox touches bottom & fills width), blend
     full-body flow + scale change so approaching walks aren't suppressed.
  5. Smooth the continuous motion score via EMA (`alpha=0.25`) to suppress 1-frame spikes
     and minor stationary micro-movements (breathing, head turn, bbox jitter).
  6. Fuse MobileNetV2 probability with motion score:
       p_fused = (1 - w_motion) * p_walking_mobilenet + w_motion * motion_score
  7. Apply rolling majority-vote smoothing over the last N frames (default 12).
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter, deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from person_detector import NanoDetPersonDetector, crop_person_with_padding
from utils import DEFAULT_IMAGE_SIZE, build_mobilenetv2, ensure_dir, get_device, get_transforms


def load_classifier(weights_path: Path, device: torch.device) -> Tuple[torch.nn.Module, List[str], int]:
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    classes: List[str] = ckpt.get("class_names", ["standing", "walking"])
    img_sz: int = int(ckpt.get("image_size", DEFAULT_IMAGE_SIZE))
    model = build_mobilenetv2(num_classes=len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, classes, img_sz


def box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


class OpticalFlowMotionEstimator:
    """Lightweight, camera-compensated optical flow motion scorer for a tracked person ROI."""

    def __init__(
        self,
        flow_scale: float = 0.5,
        ema_alpha: float = 0.25,
        # Motion thresholds in (% of body height moved per frame)
        low_thresh: float = 0.35,
        high_thresh: float = 1.45,
        lower_weight: float = 0.70,
    ) -> None:
        self.flow_scale = flow_scale
        self.ema_alpha = ema_alpha
        self.low_thresh = low_thresh
        self.high_thresh = high_thresh
        self.lower_weight = lower_weight
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_box: Optional[Tuple[int, int, int, int]] = None
        self.prev_det_frame: int = -999
        self.ema_motion: Optional[float] = None

    def reset(self) -> None:
        self.prev_gray = None
        self.prev_box = None
        self.prev_det_frame = -999
        self.ema_motion = None

    def update(
        self,
        frame_bgr: np.ndarray,
        box: Optional[Tuple[int, int, int, int]],
        frame_idx: int,
    ) -> Dict[str, float]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.flow_scale != 1.0:
            small = cv2.resize(
                gray,
                (max(16, int(gray.shape[1] * self.flow_scale)), max(16, int(gray.shape[0] * self.flow_scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = gray

        h_orig, w_orig = gray.shape[:2]
        hs, ws = small.shape[:2]
        sx, sy = ws / float(w_orig), hs / float(h_orig)

        if box is None:
            # Keep prev_gray updated so re-appearance doesn't trigger a huge multi-frame jump
            self.prev_gray = small
            self.prev_box = None
            return {
                "motion_score": self.ema_motion if self.ema_motion is not None else 0.0,
                "raw_motion_norm": 0.0,
                "lower_flow_pct": 0.0,
                "full_flow_pct": 0.0,
                "bg_flow_px": 0.0,
                "bbox_shift_pct": 0.0,
            }

        if self.prev_gray is None or (frame_idx - self.prev_det_frame) > 3:
            self.prev_gray = small
            self.prev_box = box
            self.prev_det_frame = frame_idx
            return {
                "motion_score": self.ema_motion if self.ema_motion is not None else 0.0,
                "raw_motion_norm": 0.0,
                "lower_flow_pct": 0.0,
                "full_flow_pct": 0.0,
                "bg_flow_px": 0.0,
                "bbox_shift_pct": 0.0,
            }

        # Lightweight CPU Farneback optical flow
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, small, None,
            pyr_scale=0.5, levels=2, winsize=13, iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
        )

        # Scaled box coordinates
        x1, y1, x2, y2 = box
        bx1, by1 = max(0, int(x1 * sx)), max(0, int(y1 * sy))
        bx2, by2 = min(ws, int(x2 * sx)), min(hs, int(y2 * sy))
        bw_s = max(1, bx2 - bx1)
        bh_s = max(1, by2 - by1)

        # Global camera motion compensation using MEDIAN background flow (outside padded person box)
        pad_x = int(bw_s * 0.12)
        pad_y = int(bh_s * 0.08)
        bg_mask = np.ones((hs, ws), dtype=bool)
        bg_mask[max(0, by1 - pad_y) : min(hs, by2 + pad_y), max(0, bx1 - pad_x) : min(ws, bx2 + pad_x)] = False
        if int(bg_mask.sum()) >= 100:
            bg_dx = float(np.median(flow[..., 0][bg_mask]))
            bg_dy = float(np.median(flow[..., 1][bg_mask]))
        else:
            # Close-up fills nearly the entire frame; fall back to zero global shift
            bg_dx, bg_dy = 0.0, 0.0
        bg_mag = float(np.hypot(bg_dx, bg_dy))

        # Inset person ROI slightly to avoid border pixels contaminated by bbox jitter
        in_x = int(bw_s * 0.08)
        in_y = int(bh_s * 0.05)
        rx1, ry1 = min(ws - 1, bx1 + in_x), min(hs - 1, by1 + in_y)
        rx2, ry2 = max(rx1 + 1, bx2 - in_x), max(ry1 + 1, by2 - in_y)

        roi_flow = flow[ry1:ry2, rx1:rx2]
        rel_dx = roi_flow[..., 0] - bg_dx
        rel_dy = roi_flow[..., 1] - bg_dy
        rel_mag = np.hypot(rel_dx, rel_dy)

        # Normalize to (% of person bbox height moved per frame)
        norm_factor = 100.0 / max(float(bh_s), 24.0)
        full_flow_pct = float(np.percentile(rel_mag, 75)) * norm_factor

        rh = rel_mag.shape[0]
        lower_half = rel_mag[int(rh * 0.50) :, :]
        lower_flow_pct = (float(np.percentile(lower_half, 75)) * norm_factor) if lower_half.size > 0 else full_flow_pct

        # Detect close-up where bbox covers most of frame (legs may be outside frame)
        box_area_frac = ((x2 - x1) * (y2 - y1)) / float(max(1, w_orig * h_orig))
        is_closeup = box_area_frac > 0.55

        # Safe bbox center shift (ignore discontinuous detector jumps / IoU < 0.3)
        bbox_shift_pct = 0.0
        if self.prev_box is not None and box_iou(self.prev_box, box) >= 0.30:
            pcx = 0.5 * (self.prev_box[0] + self.prev_box[2])
            pcy = 0.5 * (self.prev_box[1] + self.prev_box[3])
            ccx = 0.5 * (x1 + x2)
            ccy = 0.5 * (y1 + y2)
            shift_px = float(np.hypot(ccx - pcx, ccy - pcy))
            # Subtract estimated camera shift in original pixel coordinates
            cam_shift_orig = float(np.hypot(bg_dx / sx, bg_dy / sy))
            net_shift = max(0.0, shift_px - cam_shift_orig)
            bbox_shift_pct = (net_shift / max(float(y2 - y1), 40.0)) * 100.0
            # Clip extreme jumps caused by sudden detector re-framing
            bbox_shift_pct = min(bbox_shift_pct, 5.0)

        # Combine lower-body flow (strongest walking signal) with full-body flow & mild center translation
        if is_closeup:
            # Approaching close-up: legs may be cropped, lean on full-body relative flow
            raw_norm = 0.70 * full_flow_pct + 0.30 * lower_flow_pct + 0.15 * bbox_shift_pct
        else:
            raw_norm = self.lower_weight * lower_flow_pct + (1.0 - self.lower_weight) * full_flow_pct + 0.25 * bbox_shift_pct

        # Map physical motion (% bbox height / frame) to [0, 1] probability-like score
        score_inst = (raw_norm - self.low_thresh) / max(1e-6, self.high_thresh - self.low_thresh)
        score_inst = float(np.clip(score_inst, 0.0, 1.0))

        if self.ema_motion is None:
            self.ema_motion = score_inst
        else:
            self.ema_motion = self.ema_alpha * score_inst + (1.0 - self.ema_alpha) * self.ema_motion

        self.prev_gray = small
        self.prev_box = box
        self.prev_det_frame = frame_idx

        return {
            "motion_score": round(float(self.ema_motion), 4),
            "raw_motion_norm": round(float(raw_norm), 4),
            "lower_flow_pct": round(float(lower_flow_pct), 4),
            "full_flow_pct": round(float(full_flow_pct), 4),
            "bg_flow_px": round(float(bg_mag), 4),
            "bbox_shift_pct": round(float(bbox_shift_pct), 4),
        }


def run_pipeline_on_video(
    video_path: Path,
    weights_path: Path = Path("models_exp2/best.pt"),
    detector_onnx: Path = Path("models/detector/object_detection_nanodet_2022nov.onnx"),
    det_threshold: float = 0.35,
    smooth_window: int = 12,
    use_temporal: bool = True,
    w_motion: float = 0.45,
    low_thresh: float = 0.35,
    high_thresh: float = 1.45,
    ema_alpha: float = 0.25,
) -> Dict[str, object]:
    """Run either baseline (use_temporal=False) or optical-flow fused (use_temporal=True) pipeline."""
    device = get_device()
    detector = NanoDetPersonDetector(model_path=detector_onnx, score_threshold=det_threshold)
    model, class_names, image_size = load_classifier(weights_path, device)
    _, eval_tf = get_transforms(image_size)
    walk_idx = class_names.index("walking") if "walking" in class_names else 1

    motion_est = OpticalFlowMotionEstimator(
        flow_scale=0.5, ema_alpha=ema_alpha, low_thresh=low_thresh, high_thresh=high_thresh
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    pred_hist: Deque[int] = deque(maxlen=max(1, smooth_window))
    prob_hist: Deque[float] = deque(maxlen=max(1, smooth_window))

    frame_records: List[Dict[str, object]] = []
    det_ms, flow_ms, cls_ms = [], [], []
    detected_frames = 0
    idx = 0
    t_start = time.perf_counter()

    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            box, det_conf = detector.detect_primary_person(frame)
            t1 = time.perf_counter()
            det_ms.append((t1 - t0) * 1000.0)

            motion_info = {
                "motion_score": 0.0,
                "raw_motion_norm": 0.0,
                "lower_flow_pct": 0.0,
                "full_flow_pct": 0.0,
                "bg_flow_px": 0.0,
                "bbox_shift_pct": 0.0,
            }
            if use_temporal:
                tf0 = time.perf_counter()
                motion_info = motion_est.update(frame, box, idx)
                tf1 = time.perf_counter()
                flow_ms.append((tf1 - tf0) * 1000.0)

            if box is not None:
                detected_frames += 1
                roi_bgr = crop_person_with_padding(frame, box, pad_x_frac=0.14, pad_y_frac=0.10)
                tc0 = time.perf_counter()
                x = eval_tf(Image.fromarray(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
                probs = torch.softmax(model(x), dim=1).squeeze(0).cpu().numpy()
                tc1 = time.perf_counter()
                cls_ms.append((tc1 - tc0) * 1000.0)

                p_walk_mn = float(probs[walk_idx])
                if use_temporal:
                    p_walk_used = (1.0 - w_motion) * p_walk_mn + w_motion * motion_info["motion_score"]
                else:
                    p_walk_used = p_walk_mn

                raw_idx = 1 if p_walk_used >= 0.5 else 0
                raw_label = class_names[raw_idx]
                pred_hist.append(raw_idx)
                prob_hist.append(p_walk_used)
                vc = Counter(pred_hist)
                sm_idx, sm_votes = vc.most_common(1)[0]
                sm_label = class_names[sm_idx]
                avg_walk = float(np.mean(list(prob_hist)))
                sm_conf = avg_walk if sm_idx == 1 else (1.0 - avg_walk)
                vote_str = f"{sm_votes}/{len(pred_hist)}"
            else:
                p_walk_mn = -1.0
                p_walk_used = -1.0
                raw_label = "no_person"
                sm_label = "no_person"
                sm_conf = 0.0
                vote_str = f"0/{len(pred_hist)}"

            frame_records.append(
                {
                    "frame": idx,
                    "time_sec": round(idx / fps, 3),
                    "box": box,
                    "det_conf": round(det_conf, 3),
                    "p_walk_mobilenet": round(p_walk_mn, 4),
                    "p_walk_used": round(p_walk_used, 4),
                    "raw_label": raw_label,
                    "smooth_label": sm_label,
                    "smooth_conf": round(sm_conf, 4),
                    "vote_ratio": vote_str,
                    **motion_info,
                }
            )
            idx += 1

    cap.release()
    total_sec = max(1e-6, time.perf_counter() - t_start)

    return {
        "video": str(video_path),
        "fps_source": round(fps, 3),
        "width": w,
        "height": h,
        "frames_total": idx,
        "frames_detected": detected_frames,
        "detection_rate_pct": round(100.0 * detected_frames / max(1, idx), 2),
        "processing_sec": round(total_sec, 2),
        "cpu_fps": round(idx / total_sec, 2),
        "avg_det_ms": round(float(np.mean(det_ms)), 2) if det_ms else 0.0,
        "avg_flow_ms": round(float(np.mean(flow_ms)), 2) if flow_ms else 0.0,
        "avg_cls_ms": round(float(np.mean(cls_ms)), 2) if cls_ms else 0.0,
        "records": frame_records,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run optical-flow temporal inference on one video.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="results_temporal/temporal_out.mp4")
    p.add_argument("--weights", type=Path, default=Path("models_exp2/best.pt"))
    p.add_argument("--smooth-window", type=int, default=12)
    p.add_argument("--w-motion", type=float, default=0.45)
    p.add_argument("--low-thresh", type=float, default=0.35)
    p.add_argument("--high-thresh", type=float, default=1.45)
    p.add_argument("--ema-alpha", type=float, default=0.25)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    res = run_pipeline_on_video(
        Path(args.input),
        weights_path=args.weights,
        smooth_window=args.smooth_window,
        use_temporal=True,
        w_motion=args.w_motion,
        low_thresh=args.low_thresh,
        high_thresh=args.high_thresh,
        ema_alpha=args.ema_alpha,
    )
    print(
        f"[DONE] {args.input}: {res['frames_total']}f in {res['processing_sec']}s ({res['cpu_fps']} FPS) | "
        f"det={res['detection_rate_pct']}% | det={res['avg_det_ms']}ms flow={res['avg_flow_ms']}ms cls={res['avg_cls_ms']}ms"
    )
    out = Path(args.output)
    ensure_dir(out.parent)
    csv_path = out.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in res["records"][0].keys() if k != "box"])
        w.writeheader()
        for r in res["records"]:
            w.writerow({k: v for k, v in r.items() if k != "box"})
    print(f"[OK] Saved frame log to {csv_path}")


if __name__ == "__main__":
    main()
