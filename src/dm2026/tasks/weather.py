"""任务 3：时间序列预测——用过去 12 个时间点（2 小时）的 21 个指标预测下一时刻 CO2 (ppm)。

预处理要点：
- -9999 为缺测哨兵值，置为缺失后在连续时间段内仅前向填充，只用于输入；目标缺测的窗口不参与训练和评估。
- 时间戳存在重复与断档，窗口不跨越断档（13 个点必须是连续的 10 分钟间隔）。
- 按时间顺序划分 训练/验证/测试 = 70%/10%/20%，标准化参数只用训练段统计。
- 模型预测增量 Δ = y(t+1) - y(t)，再加回最后一个观测值，相比直接回归绝对值更易学习。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ..common import data_root, get_device, save_json, set_seed, task_dir, timer

TARGET = "CO2 (ppm)"
WINDOW = 12
STEP = pd.Timedelta("10min")
SPLIT = (0.7, 0.1)
MISSING = -9999


@dataclass
class Windows:
    x: np.ndarray  # (N, WINDOW, F) 标准化后的输入
    y: np.ndarray  # (N,) 目标 CO2
    last: np.ndarray  # (N,) 窗口最后一个时刻的 CO2（原始尺度）
    t: np.ndarray  # (N,) 目标时间戳


def load_clean(path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = pd.read_csv(path, encoding="utf-8")
    df["date"] = pd.to_datetime(df["date"], format="%Y/%m/%d %H:%M")
    df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    features = df.drop(columns="date").replace(MISSING, np.nan)
    target_valid = features[TARGET].notna().to_numpy()
    segment = (df["date"].diff() != STEP).cumsum().to_numpy()
    features = features.groupby(segment).transform(lambda s: s.ffill())
    features.insert(0, "date", df["date"])
    return features, target_valid, segment


def window_targets(target_valid: np.ndarray, segment: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """返回所有合法目标下标 t：t-window..t 处于同一连续段且 t 的目标为真实观测。"""
    t = np.arange(window, len(segment))
    return t[(segment[t] == segment[t - window]) & target_valid[t]]


def build_windows(values: np.ndarray, target: np.ndarray, idx: np.ndarray, dates, window: int = WINDOW) -> Windows:
    gather = idx[:, None] + np.arange(-window, 0)[None]
    return Windows(values[gather].astype(np.float32), target[idx], target[idx - 1], np.asarray(dates)[idx])


def prepare(seed: int = 0):
    df, target_valid, segment = load_clean(data_root() / "weather.csv")
    columns = [c for c in df.columns if c != "date"]
    raw = df[columns].to_numpy(np.float64)
    target = df[TARGET].to_numpy(np.float64)
    n = len(df)
    cut_train, cut_val = int(n * SPLIT[0]), int(n * sum(SPLIT))
    mean, std = np.nanmean(raw[:cut_train], 0), np.nanstd(raw[:cut_train], 0) + 1e-8
    raw = np.where(np.isfinite(raw), raw, mean)
    values = (raw - mean) / std
    idx = window_targets(target_valid, segment)
    parts = {
        "train": idx[idx < cut_train],
        "val": idx[(idx >= cut_train) & (idx < cut_val)],
        "test": idx[idx >= cut_val],
    }
    data = {k: build_windows(values, target, v, df["date"]) for k, v in parts.items()}
    info = {
        "rows_after_dedup": n,
        "missing_values": {c: int(v) for c, v in (pd.read_csv(data_root() / "weather.csv", encoding="utf-8") == MISSING).sum().items() if v},
        "n_segments": int(segment.max()),
        "n_windows": {k: int(len(v)) for k, v in parts.items()},
        "time_range": {k: [str(data[k].t[0]), str(data[k].t[-1])] for k in data},
        "features": columns,
    }
    return data, info


def regression_metrics(y, pred, persistence_rmse: float | None = None) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    out = {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": rmse,
        "mape_%": float(np.mean(np.abs((y - pred) / y)) * 100),
        "r2": float(r2_score(y, pred)),
    }
    if persistence_rmse:
        out["rmse_skill_vs_persistence"] = 1 - rmse / persistence_rmse
    return out


class GRURegressor(torch.nn.Module):
    def __init__(self, n_features: int, hidden: int = 64):
        super().__init__()
        self.gru = torch.nn.GRU(n_features, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = torch.nn.Sequential(torch.nn.Linear(hidden, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 1))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1]).squeeze(-1)


def train_gru(data: dict, delta_std: float, seed: int, epochs: int = 80, patience: int = 10, batch_size: int = 256):
    """张量整体放在设备上手动分批，避免 DataLoader 开销；按验证集 MAE 早停。"""
    set_seed(seed)
    device = get_device()
    tensors = {k: (torch.from_numpy(v.x).to(device), torch.from_numpy(((v.y - v.last) / delta_std).astype(np.float32)).to(device)) for k, v in data.items()}
    model = GRURegressor(data["train"].x.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loss_fn = torch.nn.HuberLoss(delta=1.0)
    x_train, y_train = tensors["train"]
    best, best_state, wait, history = float("inf"), None, 0, []
    gen = torch.Generator(device=device).manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x_train), device=device, generator=gen)
        total = 0.0
        for i in range(0, len(perm), batch_size):
            b = perm[i : i + batch_size]
            loss = loss_fn(model(x_train[b]), y_train[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(b)
        val_pred = predict_gru(model, tensors["val"][0]) * delta_std + data["val"].last
        val_mae = float(np.mean(np.abs(val_pred - data["val"].y)))
        sched.step(val_mae)
        history.append({"epoch": epoch + 1, "train_loss": total / len(perm), "val_mae": val_mae})
        if val_mae < best - 1e-4:
            best, best_state, wait = val_mae, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, tensors, history


@torch.inference_mode()
def predict_gru(model, x: torch.Tensor) -> np.ndarray:
    model.eval()
    return torch.cat([model(x[i : i + 4096]) for i in range(0, len(x), 4096)]).cpu().numpy().astype(np.float64)


def run(seed: int = 0) -> dict:
    set_seed(seed)
    out = task_dir("task3_weather")
    timings: dict = {}
    with timer("prepare", timings):
        data, info = prepare(seed)
    tr, va, te = data["train"], data["val"], data["test"]
    flat = {k: v.x.reshape(len(v.x), -1) for k, v in data.items()}
    delta_train = tr.y - tr.last
    delta_std = float(delta_train.std())

    preds_val, preds_test = {"Persistence": va.last}, {"Persistence": te.last}

    with timer("ridge", timings):
        best_alpha = min(
            (10.0**p for p in range(-2, 8)),
            key=lambda a: mean_absolute_error(va.y, va.last + Ridge(alpha=a).fit(flat["train"], delta_train).predict(flat["val"])),
        )
        ridge = Ridge(alpha=best_alpha).fit(flat["train"], delta_train)
        preds_val["Ridge"] = va.last + ridge.predict(flat["val"])
        preds_test["Ridge"] = te.last + ridge.predict(flat["test"])

    with timer("hist_gbdt", timings):
        gbdt = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.05, max_iter=600, max_leaf_nodes=31,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=30, random_state=seed,
        ).fit(flat["train"], delta_train)
        preds_val["HistGBDT"] = va.last + gbdt.predict(flat["val"])
        preds_test["HistGBDT"] = te.last + gbdt.predict(flat["test"])

    with timer("gru", timings):
        model, tensors, history = train_gru(data, delta_std, seed)
        preds_val["GRU"] = va.last + predict_gru(model, tensors["val"][0]) * delta_std
        preds_test["GRU"] = te.last + predict_gru(model, tensors["test"][0]) * delta_std

    learned = ["Ridge", "HistGBDT", "GRU"]
    preds_val["Ensemble"] = np.mean([preds_val[m] for m in learned], 0)
    preds_test["Ensemble"] = np.mean([preds_test[m] for m in learned], 0)

    p_val = float(np.sqrt(mean_squared_error(va.y, va.last)))
    p_test = float(np.sqrt(mean_squared_error(te.y, te.last)))
    val_metrics = {m: regression_metrics(va.y, p, p_val) for m, p in preds_val.items()}
    test_metrics = {m: regression_metrics(te.y, p, p_test) for m, p in preds_test.items()}
    selected = min(learned + ["Ensemble"], key=lambda m: val_metrics[m]["mae"])
    summary = {
        "data": info,
        "ridge_alpha": best_alpha,
        "gbdt_iterations": int(gbdt.n_iter_),
        "gru_epochs": len(history),
        "selected_by_val_mae": selected,
        "val": val_metrics,
        "test": test_metrics,
        "timings_s": timings,
    }
    save_json(summary, out / "metrics.json")
    save_json(history, out / "gru_history.json")
    _plot(out, te, preds_test, selected, history)
    print(f"验证集选择：{selected}")
    for m, r in test_metrics.items():
        print(f"{m:12s} MAE={r['mae']:.3f} RMSE={r['rmse']:.3f} MAPE={r['mape_%']:.3f}% R2={r['r2']:.4f}")
    return summary


def _plot(out, te: Windows, preds: dict, selected: str, history: list) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    start = int(np.argmax(te.t >= te.t[0] + np.timedelta64(7, "D")))
    sl = slice(start, start + 432)
    axes[0].plot(te.t[sl], te.y[sl], "k-", lw=1, label="truth")
    axes[0].plot(te.t[sl], preds[selected][sl], "r-", lw=0.8, label=selected)
    axes[0].set(title="Test set, 3 days", ylabel="CO2 (ppm)")
    axes[0].tick_params(axis="x", labelsize=7, rotation=20)
    axes[0].legend(fontsize=7)
    axes[1].scatter(te.y, preds[selected], s=2, alpha=0.4)
    lim = [te.y.min(), te.y.max()]
    axes[1].plot(lim, lim, "k--", lw=0.8)
    axes[1].set(xlabel="truth", ylabel="prediction", title=f"{selected} on test")
    axes[2].plot([h["epoch"] for h in history], [h["val_mae"] for h in history], "o-", ms=3)
    axes[2].set(xlabel="epoch", ylabel="val MAE (ppm)", title="GRU training")
    fig.tight_layout()
    fig.savefig(out / "weather_prediction.png", dpi=200)
    plt.close(fig)
