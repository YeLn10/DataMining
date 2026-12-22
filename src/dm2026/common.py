"""路径、随机种子、计时与评估指标等公共工具。"""

from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = PROJECT_ROOT / ".cache"


def data_root() -> Path:
    root = Path(os.environ.get("DM_DATA_ROOT", PROJECT_ROOT / "DM_2026_Dataset"))
    if not root.is_dir():
        raise FileNotFoundError(f"找不到数据集目录 {root}，请设置环境变量 DM_DATA_ROOT")
    return root


def task_dir(name: str) -> Path:
    path = OUTPUT_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_to_builtin), encoding="utf-8")


def _to_builtin(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"无法序列化 {type(value)}")


@contextmanager
def timer(label: str, store: dict | None = None):
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    if store is not None:
        store[label] = round(elapsed, 3)
    print(f"[{label}] {elapsed:.2f}s", flush=True)


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """阈值无关指标（AUROC/AP）加给定阈值下的分类指标，正类为异常。"""
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(scores) >= threshold).astype(int)
    return {
        "auroc": roc_auc_score(y_true, scores),
        "ap": average_precision_score(y_true, scores),
        "threshold": float(threshold),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "accuracy": float((pred == y_true).mean()),
    }
