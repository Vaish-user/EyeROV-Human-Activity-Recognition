"""Lightweight CPU-friendly person detection & aspect-ratio-preserving ROI cropping.

Uses OpenCV Zoo's NanoDet ONNX model (Apache License 2.0, 3.8 MB) via `cv2.dnn`.
Ensures consistent preprocessing across images and video inference:
  1. Detect persons (COCO class 0) with NMS.
  2. Expand bounding box by padding (especially generous vertically so head & feet stay visible).
  3. Pad to a square canvas (preserving aspect ratio!) before resizing to 224x224.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def letterbox_square_bgr(img_bgr: np.ndarray, pad_color: Tuple[int, int, int] = (114, 114, 114)) -> np.ndarray:
    """Pad an image symmetrically to a square canvas without distorting aspect ratio."""
    h, w = img_bgr.shape[:2]
    side = max(h, w)
    canvas = np.full((side, side, 3), pad_color, dtype=img_bgr.dtype)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    canvas[y_off : y_off + h, x_off : x_off + w] = img_bgr
    return canvas


def letterbox_square_pil(img: Image.Image, pad_color: Tuple[int, int, int] = (114, 114, 114)) -> Image.Image:
    """PIL equivalent of `letterbox_square_bgr`."""
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), pad_color)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def crop_person_with_padding(
    img_bgr: np.ndarray,
    box_xyxy: Tuple[int, int, int, int],
    pad_x_frac: float = 0.14,
    pad_y_frac: float = 0.10,
) -> np.ndarray:
    """Crop bbox with padding (clipped to frame) and preserve aspect ratio via square letterboxing."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    px = int(round(bw * pad_x_frac))
    py_top = int(round(bh * pad_y_frac))
    py_bot = int(round(bh * pad_y_frac * 1.25))  # slightly extra bottom padding to keep feet intact

    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py_top)
    cx2 = min(w, x2 + px)
    cy2 = min(h, y2 + py_bot)
    crop = img_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return letterbox_square_bgr(img_bgr)
    return letterbox_square_bgr(crop)


class NanoDetPersonDetector:
    """OpenCV DNN wrapper for OpenCV Zoo's NanoDet-Plus (`object_detection_nanodet_2022nov.onnx`)."""

    MEAN = np.array([103.53, 116.28, 123.675], dtype=np.float32)
    STD = np.array([57.375, 57.12, 58.395], dtype=np.float32)

    def __init__(
        self,
        model_path: str | Path = "models/detector/object_detection_nanodet_2022nov.onnx",
        input_size: Tuple[int, int] = (416, 416),
        score_threshold: float = 0.35,
        nms_threshold: float = 0.5,
        reg_max: int = 7,
        strides: Tuple[int, ...] = (8, 16, 32, 64),
    ) -> None:
        self.model_path = str(model_path)
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"NanoDet ONNX model not found: {self.model_path}")
        self.input_size = input_size  # (w, h)
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.reg_max = reg_max
        self.strides = strides
        self.project = np.arange(self.reg_max + 1, dtype=np.float32)
        self.net = cv2.dnn.readNetFromONNX(self.model_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.output_names = self.net.getUnconnectedOutLayersNames()
        self.anchors_mlvl = [self._get_single_level_center_priors(s) for s in self.strides]

    def _get_single_level_center_priors(self, stride: int) -> np.ndarray:
        in_w, in_h = self.input_size
        feat_w = int(in_w / stride)
        feat_h = int(in_h / stride)
        shift_x = np.arange(0, feat_w) * stride
        shift_y = np.arange(0, feat_h) * stride
        xv, yv = np.meshgrid(shift_x, shift_y)
        cx = xv.flatten() + 0.5 * (stride - 1)
        cy = yv.flatten() + 0.5 * (stride - 1)
        strides = np.full_like(cx, stride)
        return np.stack([cx, cy, strides, strides], axis=-1).astype(np.float32)

    @staticmethod
    def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
        x_max = np.max(x, axis=axis, keepdims=True)
        e_x = np.exp(x - x_max)
        return e_x / np.sum(e_x, axis=axis, keepdims=True)

    def _preprocess(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        h, w = img_bgr.shape[:2]
        in_w, in_h = self.input_size
        scale = min(in_w / w, in_h / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        pad_x = (in_w - nw) // 2
        pad_y = (in_h - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        img_norm = (canvas.astype(np.float32) - self.MEAN) / self.STD
        blob = img_norm.transpose(2, 0, 1)[np.newaxis, :, :, :]
        return blob, scale, pad_x, pad_y

    def detect_persons(self, img_bgr: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], float]]:
        """Return list of ((x1, y1, x2, y2), score) for detected persons (COCO class 0)."""
        h, w = img_bgr.shape[:2]
        blob, scale, pad_x, pad_y = self._preprocess(img_bgr)
        self.net.setInput(blob)
        outs = self.net.forward(self.output_names)

        # Separate classification (80 COCO classes) and DFL regression (4*(reg_max+1)=32) heads
        all_cls = []
        all_reg = []
        for o in outs:
            arr = o.squeeze(0) if o.ndim == 3 else o
            if arr.shape[-1] == 80:
                all_cls.append(arr)
            elif arr.shape[-1] == 4 * (self.reg_max + 1):
                all_reg.append(arr)
        if all_cls and all_reg:
            # Sort largest feature map first (stride 8 -> 16 -> 32 [-> 64])
            all_cls.sort(key=lambda a: a.shape[0], reverse=True)
            all_reg.sort(key=lambda a: a.shape[0], reverse=True)
            cls_scores = np.concatenate(all_cls, axis=0)
            bbox_preds = np.concatenate(all_reg, axis=0)
            # Match anchor priors to exact output lengths
            anchor_map = {a.shape[0]: a for a in self.anchors_mlvl}
            priors = np.concatenate([anchor_map[a.shape[0]] for a in all_cls], axis=0)
        else:
            preds = outs[0][0] if outs[0].ndim == 3 else outs[0]
            cls_scores = preds[:, :80]
            bbox_preds = preds[:, 80:]
            priors = np.concatenate(self.anchors_mlvl, axis=0)[: cls_scores.shape[0]]

        # Person = COCO class 0
        person_scores = cls_scores[:, 0]
        keep = person_scores >= self.score_threshold
        if not np.any(keep):
            return []

        scores_k = person_scores[keep]
        reg_k = bbox_preds[keep].reshape(-1, 4, self.reg_max + 1)
        priors_k = priors[keep]

        # Decode distribution focal loss distances
        reg_probs = self._softmax(reg_k, axis=-1)
        dists = np.sum(reg_probs * self.project, axis=-1) * priors_k[:, 2:3]  # [N, 4] (l, t, r, b)

        x1 = (priors_k[:, 0] - dists[:, 0] - pad_x) / scale
        y1 = (priors_k[:, 1] - dists[:, 1] - pad_y) / scale
        x2 = (priors_k[:, 0] + dists[:, 2] - pad_x) / scale
        y2 = (priors_k[:, 1] + dists[:, 3] - pad_y) / scale

        x1 = np.clip(x1, 0, w - 1)
        y1 = np.clip(y1, 0, h - 1)
        x2 = np.clip(x2, 0, w - 1)
        y2 = np.clip(y2, 0, h - 1)

        boxes_xywh = np.stack([x1, y1, np.maximum(1, x2 - x1), np.maximum(1, y2 - y1)], axis=-1).tolist()
        idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores_k.tolist(), self.score_threshold, self.nms_threshold)
        if len(idxs) == 0:
            return []

        results: List[Tuple[Tuple[int, int, int, int], float]] = []
        for idx in np.array(idxs).flatten():
            bx, by, bw, bh = boxes_xywh[idx]
            results.append(((int(bx), int(by), int(bx + bw), int(by + bh)), float(scores_k[idx])))

        # Sort by area * score so primary foreground person comes first
        results.sort(key=lambda item: ((item[0][2] - item[0][0]) * (item[0][3] - item[0][1])) * item[1], reverse=True)
        return results

    def detect_primary_person(self, img_bgr: np.ndarray) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
        dets = self.detect_persons(img_bgr)
        if not dets:
            return None, 0.0
        return dets[0]
