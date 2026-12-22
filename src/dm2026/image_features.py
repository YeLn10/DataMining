"""图像读取缓存与预训练 CNN 特征提取（WideResNet-50-2, ImageNet 预训练）。"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .common import CACHE_DIR

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _load_one(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("RGB").resize((size, size), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)


def load_images(paths: list[Path], size: int) -> torch.Tensor:
    """并行解码并缩放为 (N, 3, size, size) uint8；按文件列表与尺寸缓存到磁盘，重复实验免解码。"""
    key = hashlib.md5(("|".join(str(p) for p in paths) + f"@{size}").encode()).hexdigest()[:16]
    cache = CACHE_DIR / "images" / f"{key}.npy"
    if cache.exists():
        return torch.from_numpy(np.load(cache))
    with ThreadPoolExecutor(max_workers=8) as pool:
        arr = np.stack(list(pool.map(lambda p: _load_one(p, size), paths)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, arr)
    return torch.from_numpy(arr)


class Backbone(torch.nn.Module):
    """返回 layer1..layer4 的中间特征图；只计算到所需的最深层。"""

    def __init__(self, device: torch.device):
        super().__init__()
        from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

        net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layers = torch.nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.device = device
        self.to(device).eval()

    @torch.inference_mode()
    def forward(self, images_u8: torch.Tensor, depth: int = 4) -> list[torch.Tensor]:
        x = images_u8.to(self.device, non_blocking=True).float().div_(255)
        x = (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            x = self.stem(x)
            feats = []
            for layer in self.layers[:depth]:
                x = layer(x)
                feats.append(x)
        return [f.float() for f in feats]


def batched(backbone: Backbone, images: torch.Tensor, fn, batch_size: int = 32) -> torch.Tensor:
    return torch.cat([fn(backbone, images[i : i + batch_size]) for i in range(0, len(images), batch_size)])


def global_features(backbone: Backbone, images: torch.Tensor) -> torch.Tensor:
    """layer3 与 layer4 全局平均池化后拼接：兼顾纹理与语义。"""

    def fn(net, batch):
        f3, f4 = net(batch, depth=4)[2:]
        return torch.cat([f3.mean((2, 3)), f4.mean((2, 3))], 1).cpu()

    return batched(backbone, images, fn)


def patch_features(backbone: Backbone, images: torch.Tensor) -> torch.Tensor:
    """PatchCore 局部特征：layer2/layer3 经 3x3 邻域平均后对齐到 layer2 分辨率并拼接。

    返回 (N, H, W, 1536) float16，保存在 CPU 以节省显存。
    """

    def fn(net, batch):
        f2, f3 = net(batch, depth=3)[1:]
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.interpolate(F.avg_pool2d(f3, 3, 1, 1), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], 1).permute(0, 2, 3, 1).half().cpu()

    return batched(backbone, images, fn)
