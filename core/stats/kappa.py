"""Каппа Коэна: согласие двух наблюдателей сверх случайного (решение 22.12.2026, этап 5).

Строка таблицы — объект, две колонки — его категория у первого и у второго наблюдателя.
κ = (p₀ − pₑ) / (1 − pₑ): p₀ — доля совпадений, pₑ — доля, ожидаемая при независимых оценках
с теми же частотами категорий [предл.: Cohen 1960].

- веса: у упорядоченных категорий промах на соседнюю засчитывается частично, 1 − |i − j| / (k − 1)
  или 1 − (i − j)² / (k − 1)² [предл.: Cohen 1968];
- SE для ДИ и SE при κ = 0 для P — большие выборки [предл.: Fleiss, Cohen & Everitt 1969]; ДИ — на шкале
  arctanh κ: в имитации он ближе к 95%, чем κ ± 1.96·SE, и не выходит за 1 (tests/test_kappa.py);
- согласие по каждой категории 2nᵢᵢ / (nᵢ. + n.ᵢ) и наибольшая κ при этих частотах
  [предл.: Cicchetti & Feinstein 1990; Cohen 1960];
- систематическое расхождение частот — тест Стюарта–Максвелла [предл.: Stuart 1955; Maxwell 1970].
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from core.report.schema import Severity, StatResult
from core.stats.levels import natural_key
from core.validation.types import is_missing

WEIGHTS = ("none", "linear", "quadratic")
_MIN_N, _MIN_REST = 30, 10  # объектов или объектов вне самой частой категории меньше — ДИ слишком узкий [BioStat]
_MAX_LEVELS = 20  # категорий больше — похоже на измерения, а не на оценки [BioStat]
_PARADOX = (0.8, 0.6)  # совпадений не меньше, а κ меньше: «парадокс каппы» — одна категория преобладает [BioStat]


def cohen_kappa(table: Any, rater_a: str, rater_b: str, weights: str = "none", levels: str = "", alpha: float = 0.05) -> StatResult:
    """rater_a, rater_b — колонки двух наблюдателей; levels — порядок категорий через запятую (нужен весам)."""
    if weights not in WEIGHTS:
        raise ValueError(f"weights ∈ {WEIGHTS}")
    if rater_a == rater_b:
        raise ValueError("Выберите две разные колонки: у каждого наблюдателя своя")
    result = StatResult(method="cohen_kappa")
    from core.stats.categorical import response_order

    a, b = (["" if is_missing(v) else str(v).strip() for v in table.column_values(c)] for c in (rater_a, rater_b))
    pairs = [(u, v) for u, v in zip(a, b) if u and v]
    result.n = len(pairs)
    order = response_order([c for pair in pairs for c in pair], levels)
    if not _enough(order, result):
        return result
    at = {c: i for i, c in enumerate(order)}
    counts = np.zeros((len(order), len(order)))
    for u, v in pairs:
        counts[at[u], at[v]] += 1
    result.parameters.update({"alpha": alpha, "weights": weights, "levels": order, "first": rater_a, "second": rater_b,
                              "table": {"rows": order, "columns": order, "counts": counts.astype(int).tolist()}})
    _fill(result, counts, order, alpha)
    _notes(result, counts, order, bool(levels.strip()), alpha)
    return result


def _enough(order: list[str], result: StatResult) -> bool:
    if len(order) < 2:
        result.add_warning("kappa_one_level", "Все оценки в одной категории: согласие не с чем сравнить", Severity.ERROR)
    elif len(order) > _MAX_LEVELS:
        result.add_warning("kappa_many_levels", f"Категорий {len(order)}: это похоже на измерения", Severity.ERROR,
                           params={"k": len(order), "max": _MAX_LEVELS})
    return 2 <= len(order) <= _MAX_LEVELS


# --- Расчёт ---------------------------------------------------------------------------


def weight_matrix(k: int, weights: str) -> np.ndarray:
    """1 — полное совпадение, 0 — самый дальний промах; none — единичная матрица."""
    if weights == "none":
        return np.eye(k)
    gap = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    return 1 - gap ** (1 if weights == "linear" else 2)


def kappa(counts: np.ndarray, w: np.ndarray) -> dict:
    """κ, SE при найденной κ и SE₀ при κ = 0 [предл.: Fleiss, Cohen & Everitt 1969]."""
    n = counts.sum()
    p = counts / n
    row, col = p.sum(axis=1), p.sum(axis=0)
    chance = np.outer(row, col)
    seen, expected = float(np.sum(w * p)), float(np.sum(w * chance))
    mean = np.add.outer(w @ col, row @ w)  # средние веса строки i и столбца j
    value = (seen - expected) / (1 - expected)
    var = np.sum(p * (w - mean * (1 - value)) ** 2) - (value - expected * (1 - value)) ** 2
    var0 = np.sum(chance * (w - mean) ** 2) - expected ** 2
    scale = (1 - expected) * np.sqrt(n)
    return {"kappa": value, "observed": seen, "expected": expected,
            "se": float(np.sqrt(max(var, 0.0)) / scale), "se0": float(np.sqrt(max(var0, 0.0)) / scale)}


def kappa_interval(fit: dict, alpha: float) -> tuple[float | None, float | None]:
    """ДИ на шкале arctanh κ; None — SE нулевая (все оценки совпали или ни одна)."""
    if fit["se"] <= 1e-9 or abs(fit["kappa"]) >= 1:
        return None, None
    half = stats.norm.ppf(1 - alpha / 2) * fit["se"] / (1 - fit["kappa"] ** 2)
    return tuple(float(np.tanh(np.arctanh(fit["kappa"]) + sign * half)) for sign in (-1, 1))


def largest_kappa(counts: np.ndarray, w: np.ndarray) -> float:
    """Наибольшая κ при тех же частотах категорий: оценки обоих наблюдателей упорядочены одинаково."""
    if np.array_equal(w, np.eye(len(w))):
        p = counts / counts.sum()
        row, col = p.sum(axis=1), p.sum(axis=0)
        return float((np.minimum(row, col).sum() - row @ col) / (1 - row @ col))
    k = np.arange(len(counts))
    a, b = np.repeat(k, counts.sum(axis=1).astype(int)), np.repeat(k, counts.sum(axis=0).astype(int))
    best = np.zeros_like(counts)
    np.add.at(best, (a, b), 1)
    return kappa(best, w)["kappa"]


def marginal_test(counts: np.ndarray) -> dict | None:
    """Стюарт–Максвелл: одинаковы ли частоты категорий у двух наблюдателей; None — несовпадений нет."""
    used = np.flatnonzero(counts.sum(axis=1) + counts.sum(axis=0) - 2 * np.diag(counts) > 0)
    if used.size < 2:
        return None
    m = counts[np.ix_(used, used)]
    d = (m.sum(axis=1) - m.sum(axis=0))[:-1]
    v = np.diag(m.sum(axis=1) + m.sum(axis=0) - 2 * np.diag(m)) - m - m.T + 2 * np.diag(np.diag(m))
    v = v[:-1, :-1]
    df = int(np.linalg.matrix_rank(v))
    chi2 = float(d @ np.linalg.pinv(v, hermitian=True) @ d)
    return {"chi2": chi2, "df": df, "p": float(stats.chi2.sf(chi2, df))}


# --- Результат ----------------------------------------------------------------------------


def _fill(result: StatResult, counts: np.ndarray, order: list[str], alpha: float) -> None:
    w = weight_matrix(len(order), result.parameters["weights"])
    fit, n = kappa(counts, w), counts.sum()
    z = fit["kappa"] / fit["se0"]
    result.p_value = float(2 * stats.norm.sf(abs(z)))
    ci_low, ci_high = kappa_interval(fit, alpha)
    share = float(np.trace(counts) / n)
    low, high = _wilson(share, n, alpha)
    result.statistics.update({
        "kappa": fit["kappa"], "se": fit["se"], "z": float(z), "agreement": share, "expected_agreement": fit["expected"],
        "kappa_max": largest_kappa(counts, w)})
    result.parameters["agreement"] = {
        "kappa": fit["kappa"], "ci_lower": ci_low, "ci_upper": ci_high, "weighted_agreement": fit["observed"],
        "matches": int(np.trace(counts)), "match_share": share, "share_lower": low, "share_upper": high}
    row, col = counts.sum(axis=1), counts.sum(axis=0)
    result.parameters["categories"] = [
        {"category": c, "n_first": int(row[i]), "n_second": int(col[i]), "n_both": int(counts[i, i]),
         "agreement": float(2 * counts[i, i] / (row[i] + col[i]))} for i, c in enumerate(order)]
    if test := marginal_test(counts):
        result.parameters["marginal_test"] = test


def _wilson(share: float, n: float, alpha: float) -> tuple[float, float]:
    ci = stats.binomtest(int(round(share * n)), int(n)).proportion_ci(1 - alpha, method="wilson")
    return float(ci.low), float(ci.high)


def _notes(result: StatResult, counts: np.ndarray, order: list[str], ordered: bool, alpha: float) -> None:
    st, par = result.statistics, result.parameters
    numeric = all(natural_key(c)[0] == 0 for c in order)
    if par["weights"] != "none" and not ordered and not numeric and len(order) > 2:
        result.add_warning("kappa_order", f"Порядок категорий не задан, взят естественный: {', '.join(order)}", Severity.WARNING,
                           params={"levels": ", ".join(order)})
    if par["weights"] == "none" and len(order) > 2 and (ordered or numeric):
        result.add_warning("kappa_use_weights", "Категории упорядочены: веса засчитают близкие оценки частично", Severity.INFO)
    if st["se"] <= 1e-9:
        result.add_warning("kappa_perfect", "Все оценки совпали: ДИ по этой формуле не построить", Severity.INFO)
    used = (counts.sum(axis=1) + counts.sum(axis=0)) / (2 * counts.sum())
    top, share = int(np.argmax(used)), float(used.max())
    if result.n < _MIN_N or result.n * (1 - share) < _MIN_REST:
        result.add_warning("kappa_small", f"Объектов {result.n}, вне самой частой категории {result.n * (1 - share):.0f}: "
                           "ДИ каппы слишком узкий", Severity.WARNING, params={"n": result.n, "rest": round(result.n * (1 - share))})
    if st["agreement"] >= _PARADOX[0] and st["kappa"] < _PARADOX[1]:
        result.add_warning("kappa_paradox", f"Совпадений {100 * st['agreement']:.0f}%, а каппа мала: преобладает «{order[top]}»",
                           Severity.WARNING, params={"p": round(100 * st["agreement"]), "level": order[top], "share": round(100 * share)})
    if (test := par.get("marginal_test")) and test["p"] < alpha:
        result.add_warning("kappa_bias", "Наблюдатели пользуются категориями с разной частотой (Стюарт–Максвелл)",
                           Severity.WARNING, params={"p": float(f"{test['p']:.3g}")})
