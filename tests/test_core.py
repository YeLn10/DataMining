import numpy as np
import torch

from dm2026.memory_bank import MemoryBank, cross_fit, greedy_coreset
from dm2026.tasks.cluster import cluster_accuracy
from dm2026.tasks.weather import build_windows, window_targets


def test_cluster_accuracy_is_permutation_invariant():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    assert cluster_accuracy(y_true, np.array([2, 2, 0, 0, 1, 1])) == 1.0
    assert cluster_accuracy(y_true, np.array([0, 0, 0, 1, 1, 1])) == 4 / 6


def test_windows_do_not_cross_gaps_or_missing_targets():
    segment = np.array([1] * 6 + [2] * 6)
    valid = np.ones(12, bool)
    valid[10] = False
    idx = window_targets(valid, segment, window=3)
    assert idx.tolist() == [3, 4, 5, 9, 11]
    values = np.arange(12, dtype=float)[:, None]
    w = build_windows(values, np.arange(12.0), idx, np.arange(12), window=3)
    assert w.x[0, :, 0].tolist() == [0, 1, 2]
    assert w.last.tolist() == (idx - 1).tolist()


def test_coreset_keeps_far_points():
    x = torch.cat([torch.zeros(50, 4), torch.full((1, 4), 10.0)])
    picked = greedy_coreset(x, ratio=2 / 51)
    assert 50 in picked.tolist()


def test_coreset_does_not_repeat_indices_for_duplicate_points():
    x = torch.zeros(10, 4)
    picked = greedy_coreset(x, ratio=0.5)
    assert len(torch.unique(picked)) == len(picked)


def test_memory_bank_scores_outlier_highest():
    rng = np.random.default_rng(0)
    normal = torch.from_numpy(rng.normal(size=(200, 1, 3))).float()
    query = torch.tensor([[[0.0, 0.0, 0.0]], [[8.0, 8.0, 8.0]]])
    scores, units = MemoryBank(k=3).fit(normal.reshape(-1, 3)).sample_scores(query)
    assert units.shape == (2, 1)
    assert scores[1] > 5 * scores[0]


def test_cross_fit_out_of_fold_scores_are_not_self_matches():
    normal = torch.from_numpy(np.random.default_rng(1).normal(size=(50, 1, 2))).float()
    oof, (q,), _ = cross_fit(normal, [normal[:5]], k=1, n_folds=5)
    assert (oof > 0).all()
    assert np.isfinite(q).all() and q.shape == (5,)
