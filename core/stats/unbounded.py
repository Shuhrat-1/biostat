"""Бесконечные оценки GLM: в группе доля 0 или 1 (счёт 0) во всех повторах.

Правдоподобие растёт до β → ±∞, итерации останавливаются на случайном шаге (β = −26…−31, SE = 10⁵), и тест
Вальда даёт P ≈ 1 при полном различии групп (эффект Хаука — Доннера, 1977). Такие строки остаются без SE, ДИ и P;
вклад фактора оценивает отношение правдоподобия — ему бесконечность не мешает.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from core.report.schema import Severity, StatResult

LINKS = ("logit", "probit", "cloglog", "loglog", "log")
_LIMIT = 1e-6  # подогнанная доля ближе к 0 или 1 (счёт — доля от наибольшего среднего) — предел, а не оценка [BioStat]
_OUTSIDE = 1e-6  # часть контраста вне конечных строк: меньше — погрешность разложения

Hidden = Callable[[np.ndarray], bool]


def _at_limit(model: Any, eta: np.ndarray, link: str) -> np.ndarray:
    """Строки, где отклик — одни нули (или все m из m), и подгонка ушла туда же."""
    y, mean = model.frame["y"].to_numpy(float), np.asarray(model.family.link.inverse(eta), dtype=float)
    if link == "log":
        return (y == 0) & (mean < _LIMIT * mean.max())
    m = model.frame["m"].to_numpy(float)
    return ((y == 0) & (mean < _LIMIT)) | ((y == m) & (mean > 1 - _LIMIT))


def unbounded(model: Any, fit: dict, eta: np.ndarray, link: str) -> Hidden | None:
    """Проверка контраста (строки плана): бесконечен ли он; None — таких нет.

    Конечны только контрасты, которые выражаются через строки плана не у предела (Geyer 2009). SE для этого не
    годится: при нулевых весах ковариация бывает и 10⁵, и 0 — тогда χ² Вальда получался 156 313.
    """
    if link not in LINKS or (link != "log" and "m" not in model.frame):
        return None
    x, limit = np.asarray(fit["x"], dtype=float), _at_limit(model, eta, link)
    if not limit.any():
        return None
    scale = np.linalg.qr(x, mode="r")  # единицы ковариат и начало отсчёта не влияют
    _, values, basis = np.linalg.svd(x[~limit] @ np.linalg.inv(scale), full_matrices=True)
    rank = int((values > 1e-9 * max(values.max(initial=0.0), 1e-300)).sum())
    if rank == x.shape[1]:
        return None
    outside = basis[rank:]

    def touches(contrast: np.ndarray) -> bool:
        a = np.linalg.solve(scale.T, np.asarray(contrast, dtype=float))
        return bool(((outside @ a) ** 2).sum() > _OUTSIDE * (a @ a))

    return touches


def hide(row: dict[str, Any], keep: tuple[str, ...]) -> None:
    """Убрать числа, кроме keep: они зависят от шага, на котором остановились итерации."""
    row.update({k: None for k, v in row.items() if isinstance(v, float) and k not in keep})


def at_limit(mean: float, link: str) -> float:
    """Среднее у предела — сам предел: 0 (и 1 у долей), а не 2e-14."""
    if abs(mean) < 1e-6:
        return 0.0
    return 1.0 if link != "log" and abs(1 - mean) < 1e-6 else mean


def hide_unbounded(model: Any, fit: dict, eta: np.ndarray, link: str, params: list[dict], preds: list[dict],
                   result: StatResult) -> Hidden | None:
    """Строки параметров и средние уровней без максимума; сами средние (0, 1) — предел, они остаются."""
    touches = unbounded(model, fit, eta, link)
    if touches is None:
        return None
    for row, unit in zip(params, np.eye(len(params))):
        if touches(unit):
            hide(row, ())
    named = [p for p in preds if touches(p["row"])]
    for p in named:
        hide(p, ("natural", "mean_after"))
        p.update({k: at_limit(p[k], link) for k in ("natural", "mean_after")})
    listed = ", ".join(p["level"] for p in named) or ", ".join(r["term"] for r in params if r["estimate"] is None)
    result.add_warning("estimate_unbounded", f"Доля 0 или 100 % (счёт 0) во всех повторах: {listed}. Оценка уходит в "
                       "бесконечность, SE, ДИ и P Вальда не показаны", Severity.WARNING, params={"terms": listed})
    return touches
