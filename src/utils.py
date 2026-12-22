"""Shared utilities for EyeROV Standing vs Walking classification.

Uses standard `torchvision` when available. If `torchvision._C` is blocked by an
OS Application Control policy (seen on some Windows Smart App Control setups),
it falls back seamlessly to an exact torchvision-compatible MobileNetV2
definition loading the official ImageNet-1K V1 checkpoint
(`mobilenet_v2-b0353104.pth`) plus pure PIL/NumPy transforms. Saved checkpoints
(`models/best.pt`) remain 100% compatible with `torchvision.models.mobilenet_v2`.
"""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

CLASS_NAMES = ["standing", "walking"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_IMAGE_SIZE = 224
DEFAULT_SEED = 42
MOBILENET_V2_URL = "https://download.pytorch.org/models/mobilenet_v2-b0353104.pth"

try:
    from torchvision import models as tv_models
    from torchvision import transforms as tv_transforms
    from torchvision.datasets import ImageFolder as TVImageFolder

    HAS_TORCHVISION = True
except Exception as _tv_exc:
    HAS_TORCHVISION = False
    _TV_IMPORT_ERROR = _tv_exc


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA device if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Pure PIL/NumPy fallback transforms (identical semantics to torchvision)
# ---------------------------------------------------------------------------

def _pil_to_normalized_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def _random_resized_crop(
    img: Image.Image,
    size: int,
    scale: Tuple[float, float] = (0.75, 1.0),
    ratio: Tuple[float, float] = (0.8, 1.25),
) -> Image.Image:
    width, height = img.size
    area = float(width * height)
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        target_area = area * random.uniform(scale[0], scale[1])
        aspect = math.exp(random.uniform(log_ratio[0], log_ratio[1]))
        w = int(round(math.sqrt(target_area * aspect)))
        h = int(round(math.sqrt(target_area / aspect)))
        if 0 < w <= width and 0 < h <= height:
            top = random.randint(0, height - h)
            left = random.randint(0, width - w)
            return img.crop((left, top, left + w, top + h)).resize((size, size), Image.BILINEAR)
    # Fallback center crop
    in_ratio = width / float(height)
    if in_ratio < ratio[0]:
        w = width
        h = int(round(w / ratio[0]))
    elif in_ratio > ratio[1]:
        h = height
        w = int(round(h * ratio[1]))
    else:
        w, h = width, height
    top = (height - h) // 2
    left = (width - w) // 2
    return img.crop((left, top, left + w, top + h)).resize((size, size), Image.BILINEAR)


def _color_jitter(
    img: Image.Image,
    brightness: float = 0.25,
    contrast: float = 0.25,
    saturation: float = 0.2,
    hue: float = 0.05,
) -> Image.Image:
    ops = [
        ("brightness", brightness),
        ("contrast", contrast),
        ("saturation", saturation),
        ("hue", hue),
    ]
    random.shuffle(ops)
    out = img
    for name, strength in ops:
        if strength <= 0:
            continue
        if name == "brightness":
            out = ImageEnhance.Brightness(out).enhance(random.uniform(1.0 - strength, 1.0 + strength))
        elif name == "contrast":
            out = ImageEnhance.Contrast(out).enhance(random.uniform(1.0 - strength, 1.0 + strength))
        elif name == "saturation":
            out = ImageEnhance.Color(out).enhance(random.uniform(1.0 - strength, 1.0 + strength))
        elif name == "hue":
            # Shift H channel in HSV space using PIL
            shift = int(round(random.uniform(-strength, strength) * 255.0))
            if shift != 0:
                hsv = np.array(out.convert("HSV"), dtype=np.int16)
                hsv[..., 0] = (hsv[..., 0] + shift) % 256
                out = Image.fromarray(hsv.astype(np.uint8), mode="HSV").convert("RGB")
    return out


class _FallbackTrainTransform:
    def __init__(self, image_size: int) -> None:
        self.image_size = image_size

    def __call__(self, img: Image.Image) -> torch.Tensor:
        out = img.convert("RGB")
        out = _random_resized_crop(out, self.image_size, scale=(0.75, 1.0), ratio=(0.8, 1.25))
        if random.random() < 0.5:
            out = out.transpose(Image.FLIP_LEFT_RIGHT)
        angle = random.uniform(-10.0, 10.0)
        out = out.rotate(angle, resample=Image.BILINEAR)
        out = _color_jitter(out, brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05)
        return _pil_to_normalized_tensor(out)


class _FallbackEvalTransform:
    def __init__(self, image_size: int) -> None:
        self.image_size = image_size

    def __call__(self, img: Image.Image) -> torch.Tensor:
        out = img.convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)
        return _pil_to_normalized_tensor(out)


class SimpleImageFolder(Dataset):
    """Minimal torchvision-compatible ImageFolder dataset."""

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, root: str | Path, transform: Optional[Callable] = None) -> None:
        self.root = Path(root)
        self.transform = transform
        self.classes = sorted([d.name for d in self.root.iterdir() if d.is_dir()])
        self.class_to_idx: Dict[str, int] = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.samples: List[Tuple[str, int]] = []
        for cls_name in self.classes:
            cls_dir = self.root / cls_name
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in self.EXTENSIONS:
                    self.samples.append((str(img_path), self.class_to_idx[cls_name]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        path, target = self.samples[index]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def load_image_folder(root: str | Path, transform: Callable) -> Dataset:
    """Return torchvision ImageFolder when available, else SimpleImageFolder."""
    if HAS_TORCHVISION:
        return TVImageFolder(root=str(root), transform=transform)
    return SimpleImageFolder(root=str(root), transform=transform)


def get_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> Tuple[Callable, Callable]:
    """Return (train_transform, eval_transform) with ImageNet normalization."""
    if HAS_TORCHVISION:
        train_transform = tv_transforms.Compose(
            [
                tv_transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(0.8, 1.25)),
                tv_transforms.RandomHorizontalFlip(p=0.5),
                tv_transforms.RandomRotation(degrees=10),
                tv_transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
                tv_transforms.ToTensor(),
                tv_transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        eval_transform = tv_transforms.Compose(
            [
                tv_transforms.Resize((image_size, image_size)),
                tv_transforms.ToTensor(),
                tv_transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        return train_transform, eval_transform
    return _FallbackTrainTransform(image_size), _FallbackEvalTransform(image_size)


# ---------------------------------------------------------------------------
# Pure PyTorch MobileNetV2 (exact torchvision state_dict key compatibility)
# ---------------------------------------------------------------------------

def _make_divisible(v: float, divisor: int = 8) -> int:
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class Conv2dNormActivation(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, groups: int = 1) -> None:
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int) -> None:
        super().__init__()
        self.use_res_connect = stride == 1 and inp == oup
        hidden_dim = int(round(inp * expand_ratio))
        layers: List[nn.Module] = []
        if expand_ratio != 1:
            layers.append(Conv2dNormActivation(inp, hidden_dim, kernel_size=1))
        layers.extend(
            [
                Conv2dNormActivation(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class PureMobileNetV2(nn.Module):
    """Exact replica of torchvision.models.MobileNetV2 for environments where torchvision._C is blocked."""

    def __init__(self, num_classes: int = 1000, width_mult: float = 1.0, dropout: float = 0.2) -> None:
        super().__init__()
        input_channel = _make_divisible(32 * width_mult, 8)
        last_channel = _make_divisible(1280 * max(1.0, width_mult), 8)
        inverted_residual_setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        features: List[nn.Module] = [Conv2dNormActivation(3, input_channel, stride=2)]
        for t, c, n, s in inverted_residual_setting:
            output_channel = _make_divisible(c * width_mult, 8)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidual(input_channel, output_channel, stride, expand_ratio=t))
                input_channel = output_channel
        features.append(Conv2dNormActivation(input_channel, last_channel, kernel_size=1))
        self.features = nn.Sequential(*features)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(last_channel, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def build_mobilenetv2(num_classes: int = 2, pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    """Build MobileNetV2 with a new classification head and optional ImageNet-1K V1 weights."""
    if HAS_TORCHVISION:
        weights = tv_models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = tv_models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    print(
        f"[INFO] Using pure-PyTorch MobileNetV2 backend "
        f"(torchvision unavailable on this host: {_TV_IMPORT_ERROR})"
    )
    model = PureMobileNetV2(num_classes=1000, dropout=dropout)
    if pretrained:
        state_dict = torch.hub.load_state_dict_from_url(MOBILENET_V2_URL, progress=True, map_location="cpu")
        model.load_state_dict(state_dict, strict=True)
        print("[OK] Loaded official ImageNet-1K V1 weights (mobilenet_v2-b0353104.pth) with strict=True.")
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def set_backbone_trainable(model: nn.Module, trainable_blocks: int = 0) -> None:
    """Freeze backbone and optionally unfreeze the last N blocks in `model.features`."""
    for param in model.features.parameters():
        param.requires_grad = False

    if trainable_blocks > 0:
        for layer in model.features[-trainable_blocks:]:
            for param in layer.parameters():
                param.requires_grad = True

    for param in model.classifier.parameters():
        param.requires_grad = True


def count_trainable_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (trainable_params, total_params)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def ensure_dir(path: str | Path) -> Path:
    """Ensure directory exists and return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
