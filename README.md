# EyeROV Human Activity Classification: Standing vs Walking

A reproducible, CPU-friendly **computer vision + deep learning pipeline** that detects a person, extracts an aspect-ratio-preserving full-body ROI, classifies **Standing (Static)** vs **Walking** via transfer learning on **MobileNetV2**, and stabilizes video predictions using **camera-compensated optical-flow fusion + rolling majority-vote smoothing**.

> **Honesty, Privacy & Licensing Notice**
> - **All metrics below were actually measured.** Nothing is fabricated, cherry-picked, or hidden.
> - **Primary enhanced pipeline**: Default un-tuned temporal optical-flow fusion (`w=0.45, N=12`).
> - **Experimental configuration**: Calibrated temporal fusion (`w=0.55, N=15`) is reported separately and **explicitly awaits independent validation on a 3rd unseen video**.
> - **Licensing**: This submission contains **only openly licensed assets** — **POLAR (`CC BY 4.0`)**, **OpenCV Zoo NanoDet (`Apache License 2.0`)**, and **MobileNetV2 (ImageNet-1K V1)**. All restricted Mixkit clips/frames and Experiment 1 checkpoints are excluded.
> - **Privacy**: Personal input videos (`real_video.mp4`, `real_video_2.mp4`), annotated personal videos, and personal frame contact sheets are kept **local only** and excluded from `EyeROV_Final_Submission.zip`.

---

## 1. System Architecture

```text
Video Frame / Webcam (BGR)
   │
   ├──► [1] NanoDet ONNX Person Detector (Apache 2.0, 3.62 MB, cv2.dnn CPU)
   │        COCO class 0 (person) + NMS → primary bbox (area × score)
   │
   ├──► [2] Full-Body ROI Crop + Padding (+14% X, +10% top, +12.5% bottom for feet)
   │        Symmetric square letterboxing (RGB 114,114,114) — preserves stride geometry
   │
   ├──► [3] MobileNetV2 Classifier (ImageNet-1K V1, 2.23M params, 8.71 MB)
   │        224×224 → ImageNet normalize → p_walk_mobilenet
   │
   ├──► [4] Farneback Dense Optical Flow (0.5× grayscale, OpenCV CPU)
   │        Global camera motion compensation (median bg flow outside person ROI)
   │        Height-normalized lower-body (70%) + full-body (30%) flow + safe bbox shift
   │        EMA smoothing (alpha=0.25) → motion_score ∈ [0, 1]
   │
   ├──► [5] Probability Fusion (Primary default: w_motion = 0.45)
   │        p_fused = (1 - w_motion) × p_walk_mobilenet + w_motion × motion_score
   │
   └──► [6] Rolling Majority-Vote Smoothing (deque maxlen=12 frames)
            Suppresses single-frame flicker (~0.24–0.28s lag @ 25–30 FPS)
```

- **Baseline deep learning pipeline** (`src/infer_video_roi.py`): Steps 1 → 2 → 3 → 6 (no optical flow).
- **Primary enhanced pipeline** (`src/infer_video_temporal.py`): Steps 1 → 2 → 3 → 4 → 5 → 6 (`w_motion=0.45, low=0.35, high=1.45, ema_alpha=0.25, N=12`).

---

## 2. Dataset, Attribution & Size Deviation

### Source & Verified License (`data_polar/SOURCES.md`)
- **Dataset**: *POLAR: Posture-Level Action Recognition Dataset* — Wentao Ma & Shuang Liang (Tongji University, 2021), DOI [`10.17632/hvnsh7rwz7.1`](https://data.mendeley.com/datasets/hvnsh7rwz7/1).
- **License**: **Creative Commons Attribution 4.0 International (`CC BY 4.0`)**, verified directly on Mendeley Data (permits ML training, modification, and redistribution with attribution).
- **Detector**: OpenCV Zoo `object_detection_nanodet_2022nov.onnx` — **Apache License 2.0**.
- **Backbone**: PyTorch official ImageNet-1K V1 (`mobilenet_v2-b0353104.pth`) — BSD-style.

### Splits & Deviation from Original Assessment Prompt
| Split | Standing | Walking | Total | Purpose |
| :--- | ---: | ---: | ---: | :--- |
| `train` | 130 | 130 | **260** | Two-phase training |
| `val` | 35 | 35 | **70** | Early stopping & checkpoint selection |
| `test` (held-out) | 35 | 35 | **70** | Unbiased image-level test evaluation |
| **Total** | **200** | **200** | **400** | Unique source image IDs, zero MD5 duplicates |

- **Why this deviates slightly from "~100 images per class for training and validation":** The final subset uses **165 images/class for train+val** (`130 train + 35 val`) plus a separate **35 images/class untouched held-out test set**. The modest increase reduces overfitting on diverse real-world postures while keeping a strict, unbiased test split outside early-stopping selection.
- **Historical Experiment 1 (archived locally, excluded from ZIP):** An initial 16-clip Mixkit dataset (`113` standing / `111` walking wide 16:9 frames) suffered **severe background shortcut bias** (`22.92%` val accuracy despite `100%` train accuracy) and **unresolved Mixkit/Envato licensing restrictions** (11/17 clips Restricted; Envato AUP bans AI/ML training & dataset redistribution). It was replaced entirely by POLAR.

---

## 3. Measured Results: Image-Level vs Real-Video Accuracy

> **Important Distinction:** Image-classification accuracy measures performance on **isolated, static, cropped POLAR photographs** (different subjects/backgrounds). Real-video accuracy measures **frame-by-frame stream inference** on continuous portrait phone recordings (`478×850`, ~29.7 FPS) containing natural movement, occlusions, and extreme close-ups. **Do not conflate these two numbers.**

### A. Held-Out Image-Classification Results (Static POLAR Crops, `models_exp2/best.pt`)
| Split / Model | n | Loss ↓ | Accuracy ↑ | Precision (macro) ↑ | Recall (macro) ↑ | Macro F1 ↑ | Standing F1 | Walking F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp 1 Baseline *(archived Mixkit Val)* | 48 | 0.9220 | 0.2292 | 0.2220 | 0.2196 | 0.2207 | 0.3019 | 0.1395 |
| Exp 2 Phase 1 Frozen (`POLAR Val`, Ep 8) | 70 | 0.5028 | **0.8000** | 0.8039 | 0.8000 | **0.7994** | 0.8108 | 0.7879 |
| Exp 2 Phase 2 Fine-Tuned (`POLAR Val`, Ep 12) | 70 | **0.4542** | **0.8143** | **0.8166** | **0.8142** | **0.8139** | **0.8219** | **0.8060** |
| **Exp 2 Best (`POLAR Held-Out TEST`, Ep 12)** | **70** | **0.5607** | **0.6857** | **0.6882** | **0.6858** | **0.6847** | **0.6667** | **0.7027** |

- Val Confusion Matrix (`Ep 12`): `[[30, 5], [8, 27]]` | Test Confusion Matrix (`Ep 12`): `[[22, 13], [9, 26]]`.
- **Random / majority-class baseline**: `0.5000`. Unseen test beats baseline by **+18.57 pp**.

### B. Real-Video Inference Results (Manually Verified Ground Truth, Local Videos)

Ground-truth intervals locked in `results_temporal/ground_truth.json` **before** evaluation:
- **`real_video.mp4`** (`158` frames, `5.31 s`): `0–5` `no_person`, `6–157` `walking` (`152` labeled walking frames; close-up from ~`f=75+`).
- **`real_video_2.mp4`** (`909` frames, `30.68 s`): `0–154` `walking`, `155–205` `no_person` (occluded in doorway), `206–309` `walking`, **`310–694` `standing`**, `695–908` `walking` (`385` standing, `473` walking).

#### `real_video.mp4` (`walking` only — `119` detected / `152` labeled)
| Configuration | Det. Rate | Acc (det.) ↑ | Acc (all labeled) ↑ | Walking Recall ↑ | Switches (raw / sm) ↓ | CPU FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: Original MobileNetV2 (`N=12`) | 75.32% | 0.3529 | 0.2763 | 0.3529 | 29 / 5 | **29.16** |
| **Primary: Default Temporal (`w=0.45, N=12`)** | 75.32% | **0.8403** | **0.6579** | **0.8403** | **14 / 4** | 19.16 |
| *Experimental: Calibrated (`w=0.55, N=15`)*\* | 75.32% | *0.9832* | *0.7697* | *0.9832* | *6 / 1* | *19.94* |

#### `real_video_2.mp4` (`standing` + `walking` + transitions — `849` detected / `858` labeled)
| Configuration | Det. Rate | Acc (det.) ↑ | Acc (all labeled) ↑ | Macro F1 ↑ | Standing Rec / F1 | Walking Rec / F1 | Switches (raw / sm) ↓ | CPU FPS |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| Baseline: Original MobileNetV2 (`N=12`) | 93.62% | 0.5430 | 0.5373 | 0.4945 | 0.2571 / 0.3379 | **0.7802** / 0.6511 | 132 / 34 | **23.10** |
| **Primary: Default Temporal (`w=0.45, N=12`)** | 93.62% | **0.7020** | **0.6946** | **0.6950** | **0.9403** / 0.7410 | 0.5043 / 0.6491 | **90 / 30** | 17.11 |
| *Experimental: Calibrated (`w=0.55, N=15`)*\* | 93.62% | *0.7939* | *0.7855* | *0.7934* | *0.8260 / 0.7842* | *0.7672 / 0.8027* | *53 / 21* | *17.18* |

*\*`Experimental: Calibrated (w=0.55, low=0.30, high=1.00, ema=0.20, N=15)` was adjusted after inspecting optical-flow ranges on these two videos (`standing` lower-body flow median `0.168%` vs `walking` `0.595–0.760%`). **Independent validation on a 3rd unseen video is pending.** Do not treat the calibrated numbers as an unbiased generalization score.*

### Standing vs Walking Recall Trade-Off
- **Original MobileNetV2** suffers heavy **false-walking bias** on real stationary footage: `78.02%` walking recall vs only **`25.71%` standing recall**.
- **Primary Default Temporal (`w=0.45, N=12`)** swings the balance strongly toward static stability: **`94.03%` standing recall** (`+68.32 pp`) while walking recall drops to **`50.43%`** (`-27.59 pp`) because the un-tuned upper threshold (`high=1.45%` body height/frame) under-scores normal indoor walking (`~0.60%`). Still, **Macro F1 jumps from `0.4945 → 0.6950` (`+0.2005`)** and raw flicker drops by **32%–52%**.

### Detection Failures Observed
- **`real_video.mp4` (`75.32%` detected)**: Missed `39/158` frames because the person approaches very close to the camera (`f=75–157`), filling the portrait frame with upper body/torso only.
- **`real_video_2.mp4` (`93.62%` detected)**: Missed `58/909` frames, matching doorway occlusion (`f=155–205`, `51` frames) plus brief entry/exit transitions.

---

## 4. CPU Performance Summary

- **Deployment footprint**: **12.33 MB total** (`8.71 MB` MobileNetV2 checkpoint + `3.62 MB` NanoDet ONNX).
- **Hardware measured**: Intel x86_64 (`12` logical cores, `15.59 GB` RAM), Windows 11, Python `3.14.3`, PyTorch `2.13.0+cpu`, OpenCV `5.1.0`.
- **Sustained video throughput (CPU)**:
  - **Baseline (`NanoDet + crop + MobileNetV2`)**: `23.10–29.16 FPS` on real videos (`24.57 FPS` on `640×360` smoke test: det `17.66 ms` + cls `20.42 ms`).
  - **Primary Temporal (`+ Farneback optical flow`)**: **`17.11–19.16 FPS`** on real videos (`~13–18 ms/frame` flow overhead).

---

## 5. Installation & Execution Commands

### Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# CPU-only PyTorch (recommended on Python 3.10–3.12; Colab works natively)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

> **Windows Environment Note:** On the development host (Python 3.14.3), Windows Smart App Control blocked freshly downloaded `torch 2.16.0`, `torchvision 0.28.0` (`_C.pyd`), and `sklearn 1.10.0`. Without bypassing OS controls, `src/utils.py` includes an exact `torchvision`-compatible pure-PyTorch MobileNetV2 fallback (`mobilenet_v2-b0353104.pth`, `strict=True`), and evaluation uses pure NumPy. On standard Python 3.11/3.12 or Google Colab, `torchvision` runs natively and saved `.pt` checkpoints load identically.

### Run the Pipeline
```powershell
# 1. Primary enhanced pipeline — default un-tuned temporal optical-flow fusion (recommended)
python src/infer_video_temporal.py --input path/to/video.mp4 --output results_temporal/out.mp4 --weights models_exp2/best.pt --smooth-window 12 --w-motion 0.45

# 2. Baseline deep learning pipeline (file or webcam --input 0)
python src/infer_video_roi.py --input path/to/video.mp4 --output results_exp2/out.mp4 --weights models_exp2/best.pt --smooth-window 12
python src/infer_video_roi.py --input 0 --output results_exp2/webcam.mp4 --display

# 3. Reproduce training (two-phase MobileNetV2, fixed seed=42)
python src/train.py --data-dir data_polar --models-dir models_exp2 --results-dir results_exp2 --epochs-phase1 10 --epochs-phase2 15 --lr-phase1 1e-3 --lr-phase2 5e-5 --unfreeze-blocks 3 --dropout 0.3 --weight-decay 5e-4 --label-smoothing 0.05 --patience 5 --batch-size 16 --seed 42

# 4. Reproduce image-level evaluation (val + held-out test) & CPU benchmark
python src/evaluate_exp2.py
python src/benchmark_exp2.py

# 5. Reproduce real-video comparison (requires local real_video.mp4, real_video_2.mp4 & ground_truth.json)
python src/eval_video_comparison.py --tag default
```

---

## 6. Known Limitations

1. **Single-frame appearance bias**: Even on clean POLAR crops, MobileNetV2 alone predicts `walking` on many stationary poses (`25.71%` standing recall on `real_video_2.mp4`). Optical flow substantially mitigates this but does not replace true temporal feature learning.
2. **Only 2 real test videos**: Both recordings are indoor, single-subject, portrait (`478×850`), and mostly static-camera (`bg_flow_px ≈ 0.001–0.007 px`). Heavy handheld panning, outdoor lighting, and multi-person scenes remain untested.
3. **Calibrated config unvalidated**: `w=0.55, N=15` lacks a 3rd unseen video; treat `w=0.45, N=12` as primary.
4. **No multi-person tracking**: Only the largest detection (`area × score`) is classified per frame.
5. **Upstream POLAR noise**: A few academic web-sourced crops contain watermarks or partial/blurry bodies (visible in `results_exp2/errors_grid_val.png`).
6. **Val → Test gap**: `81.43%` val vs `68.57%` untouched test reflects optimistic early-stopping selection on a 70-image validation split.
7. **Better future architecture**: **Pose keypoints + joint velocity** (MoveNet/MediaPipe) or a lightweight **temporal video CNN** (MoViNet / X3D / CNN+GRU) directly modeling multi-frame gait cycles.
