"""任务 4：无监督疾病判断（只用正常样本训练的新颖点检测）。

主方法为 IsolationForest：患病样本集中在少数特征的尾部（feature_2 偏高，feature_3/4/6 偏低），
轴平行随机切分能用很少的切分次数把它们隔离出来。对比方法包括 kNN 距离（与任务 2 共用 MemoryBank）、
Mahalanobis(MCD)、GMM、LOF、OC-SVM。阈值不使用测试标签：取训练集 5 折“折外分数”的
(1 - ALPHA) 分位数，即把正常样本的误报率控制在约 ALPHA。
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_curve
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from ..common import best_f1_threshold, binary_metrics, data_root, save_json, set_seed, task_dir, timer
from ..memory_bank import cross_fit

ALPHA = 0.01
N_FOLDS = 5
KNN_K = 5
MAIN_METHOD = "IsolationForest"
STABILITY_SEEDS = range(5)


def load(seed: int = 0):
    root = data_root() / "thyroid"
    train = pd.read_csv(root / "train-set.csv")
    test = pd.read_csv(root / "test-set.csv")
    scaler = StandardScaler().fit(train)
    x_test = scaler.transform(test.drop(columns="label"))
    return scaler.transform(train), x_test, test["label"].to_numpy().astype(int)


def _fit_gmm(x, seed):
    models = [GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed).fit(x) for k in range(1, 9)]
    return min(models, key=lambda m: m.bic(x))


def sklearn_detectors(seed: int) -> dict:
    """每个检测器：fit(x_train) -> score(x)，分数越大越异常。"""

    def mcd(x):
        model = MinCovDet(random_state=seed).fit(x)
        return model.mahalanobis

    def gmm(x):
        model = _fit_gmm(x, seed)
        return lambda q: -model.score_samples(q)

    def lof(x):
        model = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(x)
        return lambda q: -model.score_samples(q)

    def iforest(x):
        model = IsolationForest(n_estimators=300, random_state=seed).fit(x)
        return lambda q: -model.score_samples(q)

    def ocsvm(x):
        model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(x)
        return lambda q: -model.score_samples(q)

    return {"Mahalanobis(MCD)": mcd, "GMM(BIC)": gmm, "LOF": lof, "IsolationForest": iforest, "OC-SVM": ocsvm}


def cross_fit_sklearn(fit_fn, x_train, x_test, seed):
    oof = np.zeros(len(x_train))
    for fit_idx, held_idx in KFold(N_FOLDS, shuffle=True, random_state=seed).split(x_train):
        oof[held_idx] = fit_fn(x_train[fit_idx])(x_train[held_idx])
    return oof, fit_fn(x_train)(x_test)


def knn_scores(x_train, x_test, k: int, seed: int):
    to_units = lambda x: torch.from_numpy(x).float()[:, None]
    oof, (test,), _ = cross_fit(to_units(x_train), [to_units(x_test)], k=k, n_folds=N_FOLDS, seed=seed)
    return oof, test


def run(seed: int = 0) -> dict:
    set_seed(seed)
    out = task_dir("task4_thyroid")
    x_train, x_test, y_test = load(seed)
    timings: dict = {}
    scores = {}
    with timer("kNN", timings):
        scores[f"kNN(k={KNN_K})"] = knn_scores(x_train, x_test, KNN_K, seed)
    for name, fn in sklearn_detectors(seed).items():
        with timer(name, timings):
            scores[name] = cross_fit_sklearn(fn, x_train, x_test, seed)

    results = {}
    for name, (oof, test) in scores.items():
        threshold = float(np.quantile(oof, 1 - ALPHA))
        results[name] = binary_metrics(y_test, test, threshold)
        results[name]["train_false_alarm_rate"] = float((oof >= threshold).mean())
        results[name]["oracle_best_f1(仅供参考)"] = binary_metrics(y_test, test, best_f1_threshold(y_test, test))["f1"]
    with timer("stability", timings):
        runs = []
        for s in STABILITY_SEEDS:
            oof, test = cross_fit_sklearn(sklearn_detectors(s)[MAIN_METHOD], x_train, x_test, s)
            runs.append(binary_metrics(y_test, test, float(np.quantile(oof, 1 - ALPHA))))
        stability = {m: {"mean": float(np.mean([r[m] for r in runs])), "std": float(np.std([r[m] for r in runs]))} for m in ("auroc", "ap", "f1")}
    summary = {
        "n_train": len(x_train),
        "n_test": len(x_test),
        "n_test_anomaly": int(y_test.sum()),
        "alpha": ALPHA,
        "main_method": MAIN_METHOD,
        "feature_mean_by_label": pd.DataFrame(x_test).groupby(y_test).mean().round(3).to_dict(orient="index"),
        "results": results,
        f"{MAIN_METHOD}_seed_stability": stability,
        "timings_s": timings,
    }
    save_json(summary, out / "metrics.json")
    _plot(out, scores, y_test, x_test)
    for name, m in results.items():
        print(f"{name:18s} AUROC={m['auroc']:.4f} AP={m['ap']:.4f} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.4f}")
    print(f"{MAIN_METHOD} 多种子: " + ", ".join(f"{m}={v['mean']:.4f}±{v['std']:.4f}" for m, v in stability.items()))
    return summary


def _plot(out, scores, y_test, x_test) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for name, (_, test) in scores.items():
        fpr, tpr, _ = roc_curve(y_test, test)
        axes[0].plot(fpr, tpr, lw=1, label=name)
    axes[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[0].set(xlabel="FPR", ylabel="TPR", title="ROC on test set")
    axes[0].legend(fontsize=7)
    for label, name in [(0, "normal"), (1, "disease")]:
        axes[1].scatter(x_test[y_test == label, 1], x_test[y_test == label, 3], s=4, alpha=0.5, label=name)
    axes[1].set(xlabel="feature_2 (standardized)", ylabel="feature_4 (standardized)", title="Test samples")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "thyroid_roc.png", dpi=200)
    plt.close(fig)
