"""正常样本记忆库 + kNN 距离打分，任务 2、任务 4 与跨模态拓展共用。

每个样本表示为若干“单元”嵌入（图像为 patch，表格为整条记录），
单元异常分 = 到记忆库中 k 个最近邻的平均距离，样本异常分 = 单元异常分的最大值。
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.model_selection import KFold


def greedy_coreset(x: torch.Tensor, ratio: float, proj_dim: int = 128, seed: int = 0) -> torch.Tensor:
    """贪心 k-center 核心集：迭代选取离已选集合最远的点，用随机投影加速距离计算。

    循环中下标始终是设备上的张量，不调用 int()/item()，避免每步一次 GPU->CPU 同步。
    """
    n = x.shape[0]
    m = max(1, int(round(n * ratio)))
    if m >= n:
        return torch.arange(n, device=x.device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    proj = torch.randn(x.shape[1], proj_dim, generator=gen).to(x.device, torch.float32) / proj_dim**0.5
    z = torch.cat([chunk.float() @ proj for chunk in x.split(65536)])
    sq = (z**2).sum(1)
    selected = torch.empty(m, dtype=torch.long, device=x.device)
    last = torch.randint(n, (1,), generator=gen).to(x.device)
    min_dist = torch.full((n,), float("inf"), device=x.device)
    for i in range(m):
        selected[i : i + 1] = last
        dist = torch.addmv(sq + sq[last], z, z[last].squeeze(0), alpha=-2.0)
        torch.minimum(min_dist, dist, out=min_dist)
        min_dist[selected[: i + 1]] = -torch.inf
        last = torch.argmax(min_dist, keepdim=True)
    return selected


class MemoryBank:
    def __init__(self, k: int = 1, coreset_ratio: float = 1.0, device: str | torch.device = "cpu", seed: int = 0):
        self.k = k
        self.coreset_ratio = coreset_ratio
        self.device = torch.device(device)
        self.seed = seed
        self.bank: torch.Tensor | None = None

    def fit(self, units: torch.Tensor) -> "MemoryBank":
        units = units.to(self.device)
        if self.coreset_ratio < 1.0:
            units = units[greedy_coreset(units, self.coreset_ratio, seed=self.seed)]
        self.bank = units.float()
        return self

    def unit_scores(self, units: torch.Tensor) -> torch.Tensor:
        assert self.bank is not None, "请先调用 fit"
        k = min(self.k, self.bank.shape[0])
        chunk = max(256, int(2e8 // self.bank.shape[0]))
        out = []
        for part in units.split(chunk):
            dist = torch.cdist(part.to(self.device).float(), self.bank)
            out.append(dist.topk(k, dim=1, largest=False).values.mean(1))
        return torch.cat(out)

    def sample_scores(self, units: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """units: (N, U, D)，返回样本分 (N,) 与单元分 (N, U)。"""
        n, u, d = units.shape
        unit = self.unit_scores(units.reshape(n * u, d)).reshape(n, u)
        return unit.max(1).values, unit


def cross_fit(
    normal: torch.Tensor,
    queries: list[torch.Tensor],
    k: int = 1,
    coreset_ratio: float = 1.0,
    n_folds: int = 5,
    seed: int = 0,
    device="cpu",
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """K 折交叉拟合。

    normal: (N, U, D) 训练正常样本；queries: 若干 (M, U, D) 待打分集合。
    返回：正常样本的折外分数 (N,)、每个查询集在 K 个折模型上的平均样本分 (M,) 与平均单元分 (M, U)。
    折外分数与查询分数都来自“未见过该样本”的模型，因此可直接用前者标定后者的阈值。
    """
    oof = np.zeros(len(normal))
    sample_sum = [np.zeros(len(q)) for q in queries]
    unit_sum = [np.zeros(q.shape[:2]) for q in queries]
    for fit_idx, held_idx in KFold(n_folds, shuffle=True, random_state=seed).split(np.arange(len(normal))):
        fit = normal[torch.as_tensor(fit_idx)]
        bank = MemoryBank(k, coreset_ratio, device, seed).fit(fit.reshape(-1, fit.shape[-1]))
        oof[held_idx] = bank.sample_scores(normal[torch.as_tensor(held_idx)])[0].cpu().numpy()
        for i, q in enumerate(queries):
            s, u = bank.sample_scores(q)
            sample_sum[i] += s.cpu().numpy()
            unit_sum[i] += u.cpu().numpy()
    return oof, [s / n_folds for s in sample_sum], [u / n_folds for u in unit_sum]
