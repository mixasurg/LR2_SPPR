import numpy as np
import pandas as pd
from scipy.stats import rankdata

def delphi_confidence_intervals(evals: np.ndarray) -> pd.DataFrame:
    rows = []
    for i in range(evals.shape[0]):
        row = evals[i, :]
        rmin, rmax = float(np.min(row)), float(np.max(row))
        q = (rmax - rmin) / 4.0
        rows.append({
            "Проект": f"O{i+1}",
            "min": rmin,
            "max": rmax,
            "квартиль Q": q,
            "нижняя": rmin + q,
            "верхняя": rmax - q,
        })
    return pd.DataFrame(rows)


def delphi_weighted_means(evals: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return (evals * weights).sum(axis=1) / weights.sum()


def kendall_w_with_ties(evals: np.ndarray):
    m, n = evals.shape
    ranks = np.zeros_like(evals, dtype=float)
    T_sum = 0.0
    for j in range(n):
        col = evals[:, j]
        rcol = rankdata(col, method="average")
        ranks[:, j] = rcol
        vals, counts = np.unique(col, return_counts=True)
        ties = counts[counts > 1]
        if ties.size > 0:
            T_j = np.sum(ties**3 - ties)
            T_sum += T_j
    R = ranks.sum(axis=1)
    R_bar = R.mean()
    S = np.sum((R - R_bar) ** 2)
    denom = n**2 * (m**3 - m) - n * T_sum
    W = 12.0 * S / denom if denom > 0 else 0.0
    return W, T_sum, ranks, R