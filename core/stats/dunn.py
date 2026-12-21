"""Тест Данна: попарные сравнения после Краскела–Уоллиса [предл.: Dunn 1964].

Ранги — общие для всех групп (как в H). Для пары (i, j):
z = (R̄ⱼ − R̄ᵢ) / √(σ²·(1/nᵢ + 1/nⱼ)),  σ² = N(N + 1)/12 − Σ(t³ − t)/(12(N − 1)),
где Σ(t³ − t) — поправка на совпадения. P = 2·(1 − Φ(|z|)), поправка Холма или
Бонферрони на k(k − 1)/2 пар. Знак — как у пар средних: group2 − group1.

Интервалы разности средних рангов — одновременные по Бонферрони:
± z_{1 − α/(2m)}·SE. Для графика: решение по Холму бывает смелее интервала.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

PROCEDURES = {"holm": "holm", "bonferroni": "bonferroni"}


def _rank_scale(groups: list[np.ndarray]) -> tuple[list[float], float]:
    """Средние ранги групп и σ² рангов с поправкой на совпадения."""
    pooled = np.concatenate(groups)
    ranks = stats.rankdata(pooled)
    n = pooled.size
    _, ties = np.unique(pooled, return_counts=True)
    sigma2 = n * (n + 1) / 12 - float((ties**3 - ties).sum()) / (12 * (n - 1))
    bounds = np.cumsum([0] + [g.size for g in groups])
    return [float(ranks[a:b].mean()) for a, b in zip(bounds[:-1], bounds[1:])], sigma2


def dunn_pairs(groups: list[np.ndarray], labels: list[str], alpha: float = 0.05,
               procedure: str = "holm") -> list[dict]:
    """Все пары: разность средних рангов, z, P, P с поправкой, решение и интервал."""
    mean_ranks, sigma2 = _rank_scale(groups)
    k = len(groups)
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            se = float(np.sqrt(sigma2 * (1 / groups[i].size + 1 / groups[j].size)))
            diff = mean_ranks[j] - mean_ranks[i]
            z = diff / se if se > 0 else 0.0
            rows.append({"group1": labels[i], "group2": labels[j], "rank_diff": diff, "se": se,
                         "z": z, "p": float(2 * stats.norm.sf(abs(z)))})
    adjusted = multipletests([r["p"] for r in rows], method=PROCEDURES[procedure])[1]
    crit = float(stats.norm.isf(alpha / (2 * len(rows))))
    for r, p_adj in zip(rows, adjusted):
        r.update(p_adj=float(p_adj), reject=bool(p_adj < alpha),
                 rank_ci_lower=r["rank_diff"] - crit * r["se"],
                 rank_ci_upper=r["rank_diff"] + crit * r["se"])
    return rows
