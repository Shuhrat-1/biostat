"""Стандартизованные остатки r = e / √(s²(1 − h)) и ряды для их графиков — общие для всех линейных моделей.

Рычаг h = 1 означает, что модель проходит через наблюдение точно: одно наблюдение в группе или в ячейке,
единственная точка с другим x. Остаток там 0 по построению, а r — деление 0 на 0 (rstandard в R даёт NaN).
Здесь r = 0; раньше бесконечность из 0/0 засчитывалась как выброс и лишала страницу всех графиков.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from core.report.schema import Severity, StatResult

LEVERAGE_ONE = 1 - 1e-8


def standardized(resid: np.ndarray, leverage: np.ndarray, s2: float) -> np.ndarray:
    """r = e / √(s²(1 − h)); при h = 1 — ноль."""
    e, h = np.asarray(resid, float), np.asarray(leverage, float)
    exact = h > LEVERAGE_ONE
    return np.where(exact, 0.0, e / np.sqrt(s2 * np.where(exact, 1.0, 1 - h)))


def residual_plots(fitted: np.ndarray, residuals: np.ndarray) -> dict:
    """Остатки против подогнанных и Q-Q с позициями (i − 0.375)/(n + 0.25); неопределённый остаток — 0."""
    r = np.nan_to_num(np.asarray(residuals, float), nan=0.0)
    return {"residual_vs_fitted": {"fitted": np.asarray(fitted, float).tolist(), "residuals": r.tolist()},
            "qq": {"theoretical_quantiles": blom_scores(r.size).tolist(), "sample_quantiles": np.sort(r).tolist()},
            "std_residuals": r.tolist()}


def blom_scores(n: int) -> np.ndarray:
    """Ожидаемые нормальные квантили порядковых статистик (Blom)."""
    return stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))


def note_leverage_one(result: StatResult, leverage: np.ndarray) -> None:
    """Сказать, что часть наблюдений модель повторяет точно: по ним ни выброса, ни разброса не увидеть."""
    n = int((np.asarray(leverage, float) > LEVERAGE_ONE).sum())
    if n and not any(w.code == "leverage_one" for w in result.warnings):
        result.add_warning("leverage_one", f"Наблюдений, через которые модель проходит точно: {n} (одно в группе или "
                           "единственное с таким x). Их остаток всегда 0, выброс по нему не виден.", Severity.INFO, params={"n": n})
