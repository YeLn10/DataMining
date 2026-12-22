"""拓展一：跨模态异常检测——一个框架同时处理图像（任务 2）与表格（任务 4）。

统一视角：异常 = 在“正常样本单元嵌入”的记忆库中找不到近邻的单元。
  1. 模态适配器 phi：把样本映射为一组单元嵌入
     图像 -> 冻结 CNN 的 patch 嵌入（多个单元，定位局部缺陷）
     表格 -> 标准化后的整条记录（单个单元）
  2. 共享打分器：同一个 MemoryBank（kNN 距离 + 单元最大值汇聚），只用正常样本拟合
  3. 共享标定：K 折交叉拟合得到正常样本的折外分数，归一化为 z = (s - median) / IQR，
     阈值统一取 z 的 (1 - ALPHA) 分位数，不依赖任何异常标签

所有数据集使用完全相同的打分器、超参数与阈值规则，只有适配器不同；
与任务 2/4 中针对各数据集的最佳方法对比，量化“统一”带来的损失。
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..common import binary_metrics, get_device, save_json, set_seed, task_dir, timer
from ..image_features import Backbone, load_images, patch_features
from ..memory_bank import cross_fit
from . import image_anomaly, thyroid

ALPHA = 0.05
K = 3
CORESET_RATIO = 0.1
N_FOLDS = 5


def image_units(net, paths) -> torch.Tensor:
    feats = patch_features(net, load_images(paths, image_anomaly.IMAGE_SIZE))
    return feats.reshape(feats.shape[0], -1, feats.shape[-1])


def tabular_units(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x).float()[:, None]


def unified_detector(normal: torch.Tensor, test: torch.Tensor, y_test: np.ndarray, seed: int, device) -> tuple[dict, np.ndarray, np.ndarray]:
    ratio = CORESET_RATIO if normal.shape[1] > 1 else 1.0
    oof, (scores,), _ = cross_fit(normal, [test], k=K, coreset_ratio=ratio, n_folds=N_FOLDS, seed=seed, device=device)
    median, iqr = np.median(oof), np.subtract(*np.percentile(oof, [75, 25]))
    z_oof, z_test = (oof - median) / iqr, (scores - median) / iqr
    metrics = binary_metrics(y_test, z_test, float(np.quantile(z_oof, 1 - ALPHA)))
    metrics["train_false_alarm_rate"] = float((z_oof >= metrics["threshold"]).mean())
    return metrics, z_oof, z_test


def run(seed: int = 0) -> dict:
    set_seed(seed)
    device = get_device()
    timings: dict = {}
    datasets = {}
    with timer("adapters", timings):
        net = Backbone(device)
        for category in image_anomaly.CATEGORIES:
            good, _, test, y_test = image_anomaly.load_category(category)
            datasets[f"image/{category}"] = (image_units(net, good), image_units(net, test), y_test)
        x_train, x_test, y_test = thyroid.load(seed)
        datasets["tabular/thyroid"] = (tabular_units(x_train), tabular_units(x_test), y_test)

    results, z_scores = {}, {}
    for name, (normal, test, y) in datasets.items():
        with timer(f"unified/{name}", timings):
            results[name], z_oof, z_test = unified_detector(normal, test, y, seed, device)
        z_scores[name] = (z_oof, z_test, y)
    summary = {"alpha": ALPHA, "k": K, "results": results, "timings_s": timings}
    out = task_dir("ext_cross_modal")
    save_json(summary, out / "metrics.json")
    _plot(out, z_scores)
    for name, m in results.items():
        print(f"{name:18s} AUROC={m['auroc']:.4f} AP={m['ap']:.4f} F1={m['f1']:.4f} 训练误报率={m['train_false_alarm_rate']:.3f}")
    return summary


def _plot(out, z_scores) -> None:
    fig, axes = plt.subplots(1, len(z_scores), figsize=(4 * len(z_scores), 2.8))
    for ax, (name, (z_oof, z_test, y)) in zip(axes, z_scores.items()):
        bins = np.linspace(min(z_oof.min(), z_test.min()), np.percentile(z_test, 99), 30)
        ax.hist(z_oof, bins, alpha=0.4, density=True, label="train normal (OOF)")
        ax.hist(z_test[y == 0], bins, alpha=0.5, density=True, label="test normal")
        ax.hist(z_test[y == 1], bins, alpha=0.5, density=True, label="test anomaly")
        ax.axvline(np.quantile(z_oof, 1 - ALPHA), color="k", ls="--", lw=1)
        ax.set(title=name, xlabel="normalized score z")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "cross_modal_scores.png", dpi=200)
    plt.close(fig)
