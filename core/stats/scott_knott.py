"""Группировка средних Скотта–Нотта (Scott & Knott 1974, Biometrics 30:507–512).

Средние упорядочиваются; среди разбиений на две смежные части берётся то, где
межгрупповая сумма квадратов B₀ наибольшая. Отношение правдоподобия

    λ = π / (2(π − 2)) · B₀ / σ̂₀²,  σ̂₀² = (Σ(ȳᵢ − ȳ)² + ν·s²ȳ) / (k + ν),  s²ȳ = s² / r,

сравнивается с χ² на k / (π − 2) степенях свободы. Разбиение значимо — процедура
повторяется в каждой части; иначе часть — одна группа. Группы не пересекаются: у
каждого среднего одна буква, «a» — у группы с наибольшими средними (как ScottKnott::SK).

Классика — для равной повторности r; при неравной берётся гармоническое среднее
повторностей (решение 21.12.2026) с предупреждением.
"""

from __future__ import annotations

import string

import numpy as np
from scipy import stats

FACTOR = np.pi / (2 * (np.pi - 2))


def scott_knott(levels: list[str], means: np.ndarray, n: np.ndarray, s2: float, df: float,
                alpha: float) -> dict:
    """Группы (буква → уровни), буквы уровней и шаги разбиения с B₀, λ и P."""
    order = list(np.argsort(-np.asarray(means, dtype=float), kind="stable"))
    r = float(len(n) / np.sum(1.0 / np.asarray(n, dtype=float)))  # гармоническое среднее
    s2y = s2 / r
    steps: list[dict] = []
    parts = _split(order, np.asarray(means, dtype=float), s2y, df, alpha, levels, steps)
    groups = [{"group": _letter(g), "levels": [levels[i] for i in part],
               "mean": float(np.mean([means[i] for i in part]))} for g, part in enumerate(parts)]
    letters = {levels[i]: _letter(g) for g, part in enumerate(parts) for i in part}
    return {"groups": groups, "letters": letters, "steps": steps, "r": r,
            "balanced": bool(np.all(np.asarray(n) == n[0]))}


def _split(idx: list[int], means: np.ndarray, s2y: float, df: float, alpha: float,
           levels: list[str], steps: list[dict]) -> list[list[int]]:
    """Рекурсивное разбиение упорядоченных (по убыванию) средних; части в порядке убывания."""
    k = len(idx)
    if k < 2:
        return [idx]
    y = means[idx]
    b0, cut = _best_cut(y)
    sigma2 = (float(np.sum((y - y.mean()) ** 2)) + df * s2y) / (k + df)
    lam = FACTOR * b0 / sigma2
    nu = k / (np.pi - 2)
    p = float(stats.chi2.sf(lam, nu))
    split = p < alpha
    steps.append({"levels": [levels[i] for i in idx], "k": k, "cut_after": levels[idx[cut - 1]],
                  "B0": b0, "sigma2": sigma2, "lambda": lam, "df": nu, "p": p, "split": bool(split)})
    if not split:
        return [idx]
    return (_split(idx[:cut], means, s2y, df, alpha, levels, steps)
            + _split(idx[cut:], means, s2y, df, alpha, levels, steps))


def _best_cut(y: np.ndarray) -> tuple[float, int]:
    """Наибольшая межгрупповая SS среди разбиений на первые j и остальные k − j средних."""
    y = y - y.mean()  # SS не зависит от начала отсчёта, а порог — от единиц измерения
    k, total = len(y), y.sum()
    best, cut = -1.0, 1
    for j in range(1, k):
        t1 = y[:j].sum()
        b0 = t1 ** 2 / j + (total - t1) ** 2 / (k - j) - total ** 2 / k
        if b0 > best * (1 + 1e-12):
            best, cut = float(b0), j
    return best, cut


def _letter(g: int) -> str:
    letters = string.ascii_lowercase
    return letters[g] if g < len(letters) else letters[g // 26 - 1] + letters[g % 26]
