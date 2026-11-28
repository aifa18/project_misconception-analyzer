"""Metrik ranking: MAP@k dan Recall@k (satu label benar per sampel)."""
from typing import Dict, Iterable, List, Sequence

import numpy as np


def average_precision_at_k(true_id: int, pred_ids: Sequence[int], k: int) -> float:
    """Dengan 1 label benar, AP@k = 1/rank jika label ada di top-k, selain itu 0."""
    for rank, p in enumerate(list(pred_ids)[:k], start=1):
        if p == true_id:
            return 1.0 / rank
    return 0.0


def map_at_k(y_true: Iterable[int], y_pred: Iterable[Sequence[int]], k: int) -> float:
    return float(np.mean([average_precision_at_k(t, p, k) for t, p in zip(y_true, y_pred)]))


def recall_at_k(y_true: Iterable[int], y_pred: Iterable[Sequence[int]], k: int) -> float:
    return float(np.mean([t in list(p)[:k] for t, p in zip(y_true, y_pred)]))


def evaluate(y_true: List[int], y_pred: List[Sequence[int]], ks=(1, 3, 5, 10, 25)) -> Dict[str, float]:
    out = {}
    for k in ks:
        out[f"MAP@{k}"] = map_at_k(y_true, y_pred, k)
    for k in ks:
        out[f"Recall@{k}"] = recall_at_k(y_true, y_pred, k)
    return out


if __name__ == "__main__":
    # sanity check
    y = [1, 2, 3]
    p = [[1, 9, 9], [9, 2, 9], [9, 9, 9]]
    r = evaluate(y, p, ks=(1, 3))
    assert abs(r["MAP@3"] - (1 + 0.5 + 0) / 3) < 1e-9
    assert abs(r["Recall@3"] - 2 / 3) < 1e-9
    print("metrics OK", r)
