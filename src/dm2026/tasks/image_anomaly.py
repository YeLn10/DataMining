"""任务 2：图像异常检测（PatchCore 风格的 patch 级记忆库）。

- 特征：WRN50-2 的 layer2+layer3 局部特征（3x3 邻域聚合），每个 patch 一个 1536 维向量。
- 模型：仅用训练集正常图构建记忆库（贪心核心集压缩），patch 异常分为到记忆库的最近邻距离，
  图像异常分取 patch 最大值；异常热力图由 patch 分上采样并高斯平滑得到。
- 阈值：训练集正常图做 K 折，未参与建库的正常图与训练集异常图得到“折外分数”，按 F1 选阈值；
  测试时取 K 个折模型分数的平均，保证与阈值的标定方式一致。测试标签只用于最终评估。
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from ..common import best_f1_threshold, binary_metrics, data_root, get_device, save_json, set_seed, task_dir, timer
from ..image_features import Backbone, global_features, load_images, patch_features
from ..memory_bank import cross_fit

CATEGORIES = ("hazelnut", "zipper")
IMAGE_SIZE = 256
CORESET_RATIO = 0.1
N_FOLDS = 5


def load_category(category: str):
    root = data_root() / "Image_Anomaly_Detection"
    labels = json.loads((root / "image_anomaly_labels.json").read_text(encoding="utf-8"))
    good = sorted((root / category / "train" / "good").glob("*.png"))
    bad = sorted((root / category / "train" / "bad").glob("*.png"))
    test = sorted((root / category / "test").glob("*.png"))
    y_test = np.array([labels[f"{category}/test/{p.name}"]["label"] == "bad" for p in test], dtype=int)
    return good, bad, test, y_test


def as_units(feats: torch.Tensor) -> torch.Tensor:
    """(N, H, W, D) -> (N, H*W, D)：每个 patch 是一个打分单元。"""
    return feats.reshape(feats.shape[0], -1, feats.shape[-1])


def anomaly_maps(patch_scores: np.ndarray, size: int) -> np.ndarray:
    t = torch.from_numpy(patch_scores)[:, None]
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    radius, sigma = 8, 4.0
    g = torch.exp(-(torch.arange(-radius, radius + 1) ** 2) / (2 * sigma**2))
    g = g / g.sum()
    t = F.conv2d(F.pad(t, (radius, radius, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
    t = F.conv2d(F.pad(t, (0, 0, radius, radius), mode="reflect"), g.view(1, 1, -1, 1))
    return t[:, 0].numpy()


def supervised_baseline(net, imgs_good, imgs_bad, imgs_test, seed) -> np.ndarray:
    """对照：用训练集正常+异常图的全局特征训练逻辑回归（有监督二分类）。"""
    x_train = normalize(np.vstack([global_features(net, imgs_good).numpy(), global_features(net, imgs_bad).numpy()]))
    y_train = np.r_[np.zeros(len(imgs_good)), np.ones(len(imgs_bad))]
    clf = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced", random_state=seed).fit(x_train, y_train)
    return clf.predict_proba(normalize(global_features(net, imgs_test).numpy()))[:, 1]


def run_category(category: str, net: Backbone, device, seed: int, timings: dict) -> dict:
    good, bad, test, y_test = load_category(category)
    with timer(f"{category}/load_images", timings):
        imgs = {k: load_images(v, IMAGE_SIZE) for k, v in {"good": good, "bad": bad, "test": test}.items()}
    with timer(f"{category}/patch_features", timings):
        feats = {k: patch_features(net, v) for k, v in imgs.items()}

    with timer(f"{category}/memory_bank_{N_FOLDS}fold", timings):
        oof_good, (bad_scores, scores), (_, test_units) = cross_fit(
            as_units(feats["good"]), [as_units(feats["bad"]), as_units(feats["test"])],
            k=1, coreset_ratio=CORESET_RATIO, n_folds=N_FOLDS, seed=seed, device=device,
        )
    train_scores = np.r_[oof_good, bad_scores]
    y_train = np.r_[np.zeros(len(good)), np.ones(len(bad))]
    threshold = best_f1_threshold(y_train, train_scores)

    with timer(f"{category}/supervised_baseline", timings):
        sup = supervised_baseline(net, imgs["good"], imgs["bad"], imgs["test"], seed)
    sup_threshold = 0.5

    result = {
        "n_test": int(len(test)),
        "n_test_anomaly": int(y_test.sum()),
        "train_oof": binary_metrics(y_train, train_scores, threshold),
        "PatchCore": binary_metrics(y_test, scores, threshold),
        "Supervised-LogReg": binary_metrics(y_test, sup, sup_threshold),
    }
    h, w = feats["test"].shape[1:3]
    maps = anomaly_maps(test_units.reshape(-1, h, w).astype(np.float32), IMAGE_SIZE)
    _plot(task_dir("task2_image_anomaly"), category, imgs["test"].numpy(), maps, scores, y_test, threshold)
    return result


def run(seed: int = 0) -> dict:
    set_seed(seed)
    device = get_device()
    timings: dict = {}
    with timer("load_backbone", timings):
        net = Backbone(device)
    results = {c: run_category(c, net, device, seed, timings) for c in CATEGORIES}
    for method in ("PatchCore", "Supervised-LogReg"):
        results.setdefault("mean", {})[method] = {
            m: float(np.mean([results[c][method][m] for c in CATEGORIES])) for m in ("auroc", "ap", "f1", "accuracy")
        }
    results["timings_s"] = timings
    save_json(results, task_dir("task2_image_anomaly") / "metrics.json")
    for c in (*CATEGORIES, "mean"):
        for method in ("PatchCore", "Supervised-LogReg"):
            m = results[c][method]
            print(f"{c:9s} {method:18s} AUROC={m['auroc']:.4f} AP={m['ap']:.4f} F1={m['f1']:.4f} ACC={m['accuracy']:.4f}")
    return results


def _plot(out, category, images, maps, scores, y_true, threshold, n=6) -> None:
    order = np.argsort(-scores)
    picks = list(order[:n // 2]) + list(order[-(n - n // 2):])
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4.3))
    vmax = np.percentile(maps, 99.5)
    for col, i in enumerate(picks):
        axes[0, col].imshow(images[i].transpose(1, 2, 0))
        axes[0, col].set_title(f"{'bad' if y_true[i] else 'good'} s={scores[i]:.2f}", fontsize=8)
        axes[1, col].imshow(images[i].transpose(1, 2, 0))
        axes[1, col].imshow(maps[i], cmap="jet", alpha=0.45, vmin=0, vmax=vmax)
        for ax in axes[:, col]:
            ax.axis("off")
    fig.suptitle(f"{category}: top/bottom anomaly scores (threshold={threshold:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{category}_heatmaps.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 2.6))
    bins = np.linspace(scores.min(), scores.max(), 25)
    ax.hist(scores[y_true == 0], bins, alpha=0.6, label="good")
    ax.hist(scores[y_true == 1], bins, alpha=0.6, label="bad")
    ax.axvline(threshold, color="k", ls="--", lw=1, label="threshold")
    ax.set(xlabel="anomaly score", ylabel="count", title=category)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"{category}_score_hist.png", dpi=200)
    plt.close(fig)
