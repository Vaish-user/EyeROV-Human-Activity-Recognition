# Dataset & Detector Sources (Experiment 2 — Submission Clean)

All assets included in the clean submission package (`EyeROV_Submission_Clean.zip`) come from verified, openly licensed sources that permit machine learning use and redistribution with attribution. **Zero Mixkit clips, Mixkit frames, or Mixkit-trained checkpoints are included.**

## 1. Training / Validation / Test Dataset — POLAR

- **Name**: *POLAR: Posture-Level Action Recognition Dataset*
- **Authors**: Wentao Ma & Shuang Liang (Tongji University, 2021)
- **Official Source & DOI**: https://data.mendeley.com/datasets/hvnsh7rwz7/1 (`10.17632/hvnsh7rwz7.1`)
- **Verified License**: **[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)** — verified directly on the Mendeley Data record page (permits ML training, modification, commercial use, and redistribution with attribution).
- **Mirror Used for Fast Download**: `sayantan47/POLAR-Posture-Level-Action-Recognition-Dataset` (`cropped.zip`) on Hugging Face (the mirror's YAML card sets `license: other` solely to defer to Mendeley's original terms verified above).
- **Subsampling & Leakage Prevention** (`src/prepare_polar_dataset.py`, seed `42`):
  - Official `train/`, `val/`, and `test/` splits preserved strictly.
  - Unique source image IDs enforced across splits (multiple people from the same photo never cross splits).
  - Zero duplicate MD5 hashes.
  - Upright full-body filter: `height >= 200`, `width >= 65`, `2.05 <= height/width <= 3.8`, `Laplacian variance >= 50.0`.
  - Symmetric square letterboxing (`RGB 114, 114, 114`) applied consistently across train/val/test to preserve aspect ratio and stride geometry.
  - **Final counts**: `train`: 130 standing + 130 walking = **260** | `val`: 35 + 35 = **70** | `test`: 35 + 35 = **70** (**400 images total**).
- **Upstream Caveat**: As a published web-sourced academic dataset, a small fraction of POLAR crops contain third-party watermarks (e.g., Getty Images) or borderline waist-up/motion-blurred shots. These are left transparently documented in the error analysis.

## 2. Person Detector — OpenCV Zoo NanoDet

- **Model**: `object_detection_nanodet_2022nov.onnx` (3.62 MB ONNX)
- **Source**: https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet
- **License**: **Apache License 2.0** (`models/detector/LICENSE` included)

## 3. Classification Backbone — MobileNetV2

- **Pretrained Weights**: Official PyTorch ImageNet-1K V1 (`mobilenet_v2-b0353104.pth`)
- **License**: BSD-style (PyTorch / torchvision official model zoo)

## Citation

```bibtex
@dataset{ma2021polar,
  author    = {Ma, Wentao and Liang, Shuang},
  title     = {POLAR: Posture-level Action Recognition Dataset},
  year      = {2021},
  publisher = {Mendeley Data},
  version   = {V1},
  doi       = {10.17632/hvnsh7rwz7.1},
  url       = {https://data.mendeley.com/datasets/hvnsh7rwz7/1}
}
```
