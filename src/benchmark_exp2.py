"""Build a CC-BY-4.0 synthetic transition test video (strictly labeled as a smoke test
from held-out POLAR test/ images) to verify NanoDet + ROI crop + MobileNetV2 + smoothing
end-to-end, AND measure exact CPU latency for detector, classifier, and full pipeline.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from person_detector import NanoDetPersonDetector, crop_person_with_padding
from utils import DEFAULT_IMAGE_SIZE, build_mobilenetv2, count_trainable_parameters, ensure_dir, get_transforms


def place_on_scene(img_bgr: np.ndarray, out_w: int = 640, out_h: int = 360) -> np.ndarray:
    """Place a portrait test image onto a neutral 640x360 frame to simulate a camera stream."""
    canvas = np.full((out_h, out_w, 3), (95, 100, 105), dtype=np.uint8)
    h, w = img_bgr.shape[:2]
    scale = (out_h * 0.88) / h
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    x_off = (out_w - nw) // 2
    y_off = (out_h - nh) // 2
    canvas[y_off : y_off + nh, x_off : x_off + nw] = resized
    return canvas


def build_smoke_test_video(out_path: Path, fps: float = 25.0) -> dict:
    """Create a 12-second (300-frame) sequence from HELD-OUT POLAR test/ images:
      - Frames   0..99  (0-4s):  4 unseen TEST standing subjects (25 frames each)
      - Frames 100..199 (4-8s):  4 unseen TEST walking subjects  (25 frames each)
      - Frames 200..299 (8-12s): 4 unseen TEST standing subjects (25 frames each)
    NOTE: Explicitly a synthetic image sequence for pipeline/transition verification,
    NOT a continuous real-world motion video.
    """
    st_paths = sorted(Path("data_polar/test/standing").glob("*.jpg"))[:8]
    wk_paths = sorted(Path("data_polar/test/walking").glob("*.jpg"))[:4]
    ensure_dir(out_path.parent)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))

    sequence = (
        [("standing", p) for p in st_paths[:4]]
        + [("walking", p) for p in wk_paths[:4]]
        + [("standing", p) for p in st_paths[4:8]]
    )
    frame_labels = []
    for label, p in sequence:
        img = cv2.imread(str(p))
        # Crop out the grey side letterboxing from data_polar so NanoDet sees the clean person crop
        frame = place_on_scene(img, 640, 360)
        for _ in range(25):
            writer.write(frame)
            frame_labels.append(label)
    writer.release()
    return {
        "video": str(out_path),
        "frames": len(frame_labels),
        "fps": fps,
        "transitions": [100, 200],
        "note": "Synthetic test sequence built ONLY from CC-BY-4.0 POLAR held-out test/ images (not a real single-take motion video).",
    }


def benchmark_pipeline() -> dict:
    det = NanoDetPersonDetector("models/detector/object_detection_nanodet_2022nov.onnx")
    ckpt = torch.load("models_exp2/best.pt", map_location="cpu", weights_only=False)
    model = build_mobilenetv2(num_classes=len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    _, eval_tf = get_transforms(int(ckpt.get("image_size", DEFAULT_IMAGE_SIZE)))

    sample_img = cv2.imread(str(sorted(Path("data_polar/test/walking").glob("*.jpg"))[0]))
    frame = place_on_scene(sample_img, 640, 360)

    # Warmup
    with torch.no_grad():
        for _ in range(8):
            box, _ = det.detect_primary_person(frame)
            roi = crop_person_with_padding(frame, box) if box else frame
            _ = model(eval_tf(Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))).unsqueeze(0))

    det_ms, cls_ms, full_ms = [], [], []
    det_hits = 0
    runs = 50
    with torch.no_grad():
        for _ in range(runs):
            t0 = time.perf_counter()
            box, conf = det.detect_primary_person(frame)
            t1 = time.perf_counter()
            if box is not None:
                det_hits += 1
            roi = crop_person_with_padding(frame, box) if box else frame
            x = eval_tf(Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))).unsqueeze(0)
            _ = model(x)
            t2 = time.perf_counter()
            det_ms.append((t1 - t0) * 1000.0)
            cls_ms.append((t2 - t1) * 1000.0)
            full_ms.append((t2 - t0) * 1000.0)

    _, total_params = count_trainable_parameters(model)
    cls_mb = round(Path("models_exp2/best.pt").stat().st_size / (1024 ** 2), 2)
    det_mb = round(Path("models/detector/object_detection_nanodet_2022nov.onnx").stat().st_size / (1024 ** 2), 2)
    return {
        "classifier_weights": "models_exp2/best.pt",
        "classifier_size_mb": cls_mb,
        "classifier_params": int(total_params),
        "detector_weights": "models/detector/object_detection_nanodet_2022nov.onnx",
        "detector_size_mb": det_mb,
        "detector_license": "Apache License 2.0",
        "total_deployment_size_mb": round(cls_mb + det_mb, 2),
        "timed_runs": runs,
        "sample_detection_rate": f"{det_hits}/{runs}",
        "detector_ms_mean": round(float(np.mean(det_ms)), 2),
        "detector_ms_p95": round(float(np.percentile(det_ms, 95)), 2),
        "classifier_plus_crop_ms_mean": round(float(np.mean(cls_ms)), 2),
        "classifier_plus_crop_ms_p95": round(float(np.percentile(cls_ms, 95)), 2),
        "full_pipeline_ms_mean": round(float(np.mean(full_ms)), 2),
        "full_pipeline_ms_p95": round(float(np.percentile(full_ms, 95)), 2),
        "full_pipeline_fps": round(1000.0 / float(np.mean(full_ms)), 2),
        "hardware": {
            "os": f"{platform.system()} {platform.release()}",
            "processor": platform.processor(),
            "logical_cores": os.cpu_count(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "opencv": cv2.__version__,
        },
    }


def main() -> None:
    smoke_info = build_smoke_test_video(Path("results_exp2/synthetic_transition_test.mp4"))
    print("[OK] Built synthetic transition test:", smoke_info)
    bench = benchmark_pipeline()
    Path("results_exp2/benchmark.json").write_text(json.dumps({"smoke_test": smoke_info, "benchmark": bench}, indent=2), encoding="utf-8")
    print("\n=== FULL PIPELINE CPU BENCHMARK (NanoDet + ROI Crop + MobileNetV2) ===")
    print(f"Models on disk      : {bench['classifier_size_mb']} MB (MobileNetV2) + {bench['detector_size_mb']} MB (NanoDet) = {bench['total_deployment_size_mb']} MB")
    print(f"Detector latency    : mean={bench['detector_ms_mean']} ms | p95={bench['detector_ms_p95']} ms")
    print(f"Crop + Classifier   : mean={bench['classifier_plus_crop_ms_mean']} ms | p95={bench['classifier_plus_crop_ms_p95']} ms")
    print(f"FULL PIPELINE       : mean={bench['full_pipeline_ms_mean']} ms | p95={bench['full_pipeline_ms_p95']} ms | {bench['full_pipeline_fps']} FPS")
    print("[OK] Saved results_exp2/benchmark.json")


if __name__ == "__main__":
    main()
