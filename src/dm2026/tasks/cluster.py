"""任务 1：图像无监督聚类。

流程：预训练 CNN 全局特征 -> L2 归一化 -> PCA 降维 -> 聚类；
K 由轮廓系数在无标签条件下选取，标签只用于最终评估。
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

from ..common import data_root, get_device, save_json, set_seed, task_dir, timer
from ..image_features import Backbone, global_features, load_images

IMAGE_SIZE = 224
PCA_DIM = 64
K_RANGE = range(2, 11)


def cluster_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """匈牙利算法将簇与类别一一匹配后的准确率。"""
    classes, clusters = np.unique(y_true), np.unique(y_pred)
    table = np.array([[np.sum((y_pred == c) & (y_true == t)) for t in classes] for c in clusters])
    rows, cols = linear_sum_assignment(-table)
    return float(table[rows, cols].sum() / len(y_true))


def handcrafted_features(images: np.ndarray) -> np.ndarray:
    """基线：RGB 颜色直方图 + 4x4 网格梯度方向直方图（简化 HOG）。"""
    small = images[:, :, ::4, ::4].astype(np.float32) / 255
    color = np.concatenate([np.stack([np.histogram(ch, 16, (0, 1))[0] for ch in img]).ravel()[None] for img in small])
    gray = small.mean(1)
    gy, gx = np.gradient(gray, axis=(1, 2))
    mag, ang = np.hypot(gx, gy), (np.arctan2(gy, gx) % np.pi)
    bins = np.minimum((ang / np.pi * 9).astype(int), 8)
    n, h, w = gray.shape
    cell_h, cell_w = h // 4, w // 4
    hog = np.zeros((n, 4, 4, 9), np.float32)
    for i in range(4):
        for j in range(4):
            sl = (slice(None), slice(i * cell_h, (i + 1) * cell_h), slice(j * cell_w, (j + 1) * cell_w))
            for b in range(9):
                hog[:, i, j, b] = np.where(bins[sl] == b, mag[sl], 0).sum((1, 2))
    return np.hstack([normalize(color.astype(np.float32)), normalize(hog.reshape(n, -1))])


def embed(features: np.ndarray, seed: int) -> np.ndarray:
    x = normalize(features)
    return PCA(n_components=min(PCA_DIM, x.shape[1]), random_state=seed).fit_transform(x)


def make_algorithms(k: int, seed: int) -> dict:
    return {
        "KMeans": lambda x: KMeans(k, n_init=20, random_state=seed).fit_predict(x),
        "GMM": lambda x: GaussianMixture(k, covariance_type="diag", n_init=5, random_state=seed).fit_predict(x),
        "Agglomerative(Ward)": lambda x: AgglomerativeClustering(k, linkage="ward").fit_predict(x),
        "Spectral(kNN)": lambda x: SpectralClustering(
            k, affinity="nearest_neighbors", n_neighbors=10, random_state=seed
        ).fit_predict(x),
    }


def evaluate(y_true, y_pred, x) -> dict:
    return {
        "acc": cluster_accuracy(y_true, y_pred),
        "nmi": normalized_mutual_info_score(y_true, y_pred),
        "ari": adjusted_rand_score(y_true, y_pred),
        "silhouette": float(silhouette_score(x, y_pred)),
    }


def run(seed: int = 0) -> dict:
    set_seed(seed)
    out = task_dir("task1_cluster")
    root = data_root() / "Cluster"
    labels = json.loads((root / "cluster_labels.json").read_text(encoding="utf-8"))
    names = sorted(labels)
    classes = sorted(set(labels.values()))
    y_true = np.array([classes.index(labels[n]) for n in names])
    timings: dict = {}

    with timer("load_images", timings):
        images = load_images([root / "dataset" / n for n in names], IMAGE_SIZE)
    with timer("cnn_features", timings):
        cnn = global_features(Backbone(get_device()), images).numpy()
    with timer("handcrafted_features", timings):
        hand = handcrafted_features(images.numpy())

    x_cnn = embed(cnn, seed)
    k_curve = {k: float(silhouette_score(x_cnn, KMeans(k, n_init=10, random_state=seed).fit_predict(x_cnn))) for k in K_RANGE}
    k_best = max(k_curve, key=k_curve.get)
    print(f"轮廓系数选择 K={k_best}")

    results = {}
    predictions = {}
    for feat_name, x in {"CNN(WRN50-2)": x_cnn, "Handcrafted(Color+HOG)": embed(hand, seed)}.items():
        for algo_name, algo in make_algorithms(k_best, seed).items():
            with timer(f"{feat_name}/{algo_name}", timings):
                pred = algo(x)
            results[f"{feat_name} + {algo_name}"] = evaluate(y_true, pred, x)
            predictions[(feat_name, algo_name)] = pred

    main_pred = predictions[("CNN(WRN50-2)", "KMeans")]
    _plot(out, x_cnn, y_true, main_pred, classes, k_curve, images.numpy())
    summary = {
        "selected_k": k_best,
        "silhouette_by_k": k_curve,
        "results": results,
        "confusion": _confusion(y_true, main_pred, classes),
        "timings_s": timings,
    }
    save_json(summary, out / "metrics.json")
    for name, m in results.items():
        print(f"{name:45s} ACC={m['acc']:.4f} NMI={m['nmi']:.4f} ARI={m['ari']:.4f}")
    return summary


def _confusion(y_true, y_pred, classes) -> dict:
    return {f"cluster_{c}": {classes[t]: int(np.sum((y_pred == c) & (y_true == t))) for t in np.unique(y_true)} for c in np.unique(y_pred)}


def _plot(out, x, y_true, y_pred, classes, k_curve, images) -> None:
    xy = TSNE(2, random_state=0, init="pca", perplexity=30).fit_transform(x)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(list(k_curve), list(k_curve.values()), "o-")
    axes[0].set(xlabel="K", ylabel="Silhouette", title="Choosing K")
    for ax, lab, title, names in [(axes[1], y_true, "Ground truth", classes), (axes[2], y_pred, "KMeans clusters", None)]:
        for c in np.unique(lab):
            m = lab == c
            ax.scatter(xy[m, 0], xy[m, 1], s=6, label=names[c] if names else f"C{c}")
        ax.set(title=title, xticks=[], yticks=[])
        ax.legend(fontsize=7, markerscale=2)
    fig.tight_layout()
    fig.savefig(out / "cluster_tsne.png", dpi=200)
    plt.close(fig)

    clusters = np.unique(y_pred)
    fig, axes = plt.subplots(len(clusters), 6, figsize=(6, len(clusters)))
    rng = np.random.default_rng(0)
    for r, c in enumerate(clusters):
        idx = rng.choice(np.flatnonzero(y_pred == c), 6, replace=False)
        for col, i in enumerate(idx):
            axes[r, col].imshow(images[i].transpose(1, 2, 0))
            axes[r, col].axis("off")
        axes[r, 0].set_title(f"C{c}", fontsize=7, loc="left")
    fig.tight_layout(pad=0.2)
    fig.savefig(out / "cluster_samples.png", dpi=150)
    plt.close(fig)
