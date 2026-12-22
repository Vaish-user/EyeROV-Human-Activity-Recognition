# Temporal Optical-Flow Comparison Report (Real-World Videos)

No existing models, checkpoints, datasets, evaluation files, or `EyeROV_Submission_Clean.zip` were modified or overwritten.

## 1. Ground-Truth Activity Intervals (Locked Before Evaluation)

Manually verified from timestamped contact sheets (`results_temporal/gt_sheet_real_video*.png`) and zoomed transition sheets (`results_temporal/zoom_*.png`), saved in `results_temporal/ground_truth.json`:

- **`real_video.mp4`** (`478×850`, `29.744 FPS`, `158` frames, `5.31 s`):
  - `0–5`: `no_person` (empty doorway)
  - `6–157`: `walking` (`152` labeled walking frames; close-up upper body from ~`f=75+`)
- **`real_video_2.mp4`** (`478×850`, `29.626 FPS`, `909` frames, `30.68 s`):
  - `0–154`: `walking` (walks away; brief pivot around `f=90–105`)
  - `155–205`: `no_person` (occluded inside doorway)
  - `206–309`: `walking` (walks back out into foreground)
  - `310–694`: `standing` (`385` full-body stationary standing frames; minor head/arm shifts only)
  - `695–908`: `walking` (steps left, turns, walks forward)

## 2. Quantitative Comparison (Measured Separately Per Video)

### A. `real_video.mp4` (`walking` only — 152 labeled frames, 119 detected)

| Pipeline | Params | Det. Rate | Acc (on det.) ↑ | Acc (all labeled) ↑ | Walking Recall ↑ | Switches (raw / sm) ↓ | CPU FPS | Avg Stage (det / flow / cls) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Original (MNv2 + vote) | `N=12` | 75.32% | 0.3529 | 0.2763 | 0.3529 | 29 / 5 | **29.16** | — |
| **Temporal Default (un-tuned)** | `w=0.45, low=0.35, high=1.45, ema=0.25, N=12` | 75.32% | **0.8403** | **0.6579** | **0.8403** | **14 / 4** | 19.16 | `flow=13.38 ms` |
| Original (MNv2 + vote) | `N=15` | 75.32% | 0.3445 | 0.2697 | 0.3445 | 29 / 3 | **29.95** | — |
| Temporal Sensitivity *(calibrated)* | `w=0.55, low=0.30, high=1.00, ema=0.20, N=15` | 75.32% | **0.9832** | **0.7697** | **0.9832** | **6 / 1** | 19.94 | `flow=12.57 ms` |

### B. `real_video_2.mp4` (`standing` + `walking` + transitions — 858 labeled frames, 849 detected)

| Pipeline | Params | Det. Rate | Acc (on det.) ↑ | Acc (all labeled) ↑ | Macro F1 ↑ | Standing Rec / F1 | Walking Rec / F1 | Switches (raw / sm) ↓ | CPU FPS | Avg Flow |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| Original (MNv2 + vote) | `N=12` | 93.62% | 0.5430 | 0.5373 | 0.4945 | 0.2571 / 0.3379 | **0.7802** / 0.6511 | 132 / 34 | **23.10** | — |
| **Temporal Default (un-tuned)** | `w=0.45, low=0.35, high=1.45, ema=0.25, N=12` | 93.62% | **0.7020** | **0.6946** | **0.6950** | **0.9403** / 0.7410 | 0.5043 / 0.6491 | **90 / 30** | 17.11 | `17.66 ms` |
| Original (MNv2 + vote) | `N=15` | 93.62% | 0.5536 | 0.5478 | 0.5042 | 0.2623 / 0.3477 | **0.7953** / 0.6607 | 132 / 20 | **23.56** | — |
| Temporal Sensitivity *(calibrated)* | `w=0.55, low=0.30, high=1.00, ema=0.20, N=15` | 93.62% | **0.7939** | **0.7855** | **0.7934** | **0.8260 / 0.7842** | **0.7672 / 0.8027** | **53 / 21** | 17.18 | `17.51 ms` |

## 3. Measured Optical-Flow Motion Distributions

Camera-compensated 75th-percentile relative flow magnitude (% of person bbox height moved per frame):

- `real_video_2.mp4` — **Standing (`n=385`)**: `lower_flow_pct` median = **`0.168%`** (IQR `0.056–0.352%`), `full_flow_pct` median = `0.214%`, `bg_flow_px` median = `0.001 px`.
- `real_video_2.mp4` — **Walking (`n=464`)**: `lower_flow_pct` median = **`0.595%`** (IQR `0.390–0.819%`), `full_flow_pct` median = `0.675%`, `bg_flow_px` median = `0.001 px`.
- `real_video.mp4` — **Walking (`n=119`)**: `lower_flow_pct` median = **`0.760%`** (IQR `0.517–1.124%`), `full_flow_pct` median = `0.809%`, `bg_flow_px` median = `0.007 px`.

Notice the clean separation between `standing` p75 (`0.352%`) and `walking` p25 (`0.390%`).

## 4. Honest Methodological Caveats

1. **Un-tuned Default vs Sensitivity Check**: The **un-tuned default** run (`w=0.45, low=0.35, high=1.45`) had zero peeking at test videos and should be treated as the primary unbiased result (`35.29% → 84.03%` on `real_video.mp4`, `54.30% → 70.20%` and Macro F1 `0.4945 → 0.6950` on `real_video_2.mp4`). The `sensitivity_w055` run adjusted scalar thresholds using the observed motion ranges on these same 2 videos, so it may be mildly optimistic and should be validated on a **3rd unseen video** before claiming generalization.
2. **FPS Trade-off**: Adding Farneback optical flow adds **`~13–18 ms/frame`**, reducing throughput from `23–29 FPS` → **`17–20 FPS`** on CPU (still comfortably interactive).
3. **Static Camera Limitation**: Both test videos were filmed mostly on a stationary camera (`bg_flow_px ≈ 0.001–0.007 px`). Median background subtraction is implemented, but heavy handheld panning/shaking remains untested.
4. **Close-up Detection**: In `real_video.mp4`, NanoDet detection rate is `75.32%` because the subject fills the frame close-up (`f=75–157`).

## 5. Artifacts Saved (in `results_temporal/`)

- Side-by-side comparison videos (default un-tuned run): `compare_real_video.mp4`, `compare_real_video_2.mp4`
- Timeline plots: `timeline_real_video.png`, `timeline_real_video_2.png`
- Ground-truth contact sheets & JSON: `gt_sheet_real_video.png`, `gt_sheet_real_video_2.png`, `ground_truth.json`
- Full metrics JSON: `comparison_metrics_default.json`, `comparison_metrics_sensitivity_w055.json`

## 6. Recommendation for EyeROV Submission

**Strongly recommend submitting the improved Temporal Optical-Flow Fusion pipeline (`src/infer_video_temporal.py`) as an opt-in enhancement alongside the original MobileNetV2 pipeline**, citing the **un-tuned default numbers** as the primary unbiased evidence (`+48.74 pp` on `real_video.mp4`, `+15.90 pp` accuracy and `+0.2005` Macro F1 on `real_video_2.mp4`, `32–52%` fewer raw flickers, **17–19 FPS on CPU**) and presenting `sensitivity_w055` (`79.39%` / `0.7934` F1) as a promising threshold calibration pending a 3rd unseen video check.
