"""Повторность без пилотных данных: фоновая вариация задана числом (гл. 10).

Фоновая вариация — одним из способов: s², SD, %CV со средним, размах (max − min)/4
(стр. 245). Таблица n = 2…n_max — та же, что у расчёта по пилоту (Tables 10.1, 10.3).
Второе значение вариации — неблагоприятный сценарий: повторность сильно зависит
от s² (Example 10.1A, s² от 50 до 100), поэтому итог даёт n для обоих значений.
"""

from __future__ import annotations

import math

from core.report.schema import Severity, StatResult
from core.stats.power import (DESIGNS, _ALTERNATIVES, _fill_planning, _recommended_n,
                              replication_table, sigma_from_range)

KINDS = ("s2", "sd", "cv", "range")


def background_s2(kind: str, value: float, mean: float = 0.0) -> float | None:
    """s² по заданному способу; None — значение не годится (≤ 0, нет среднего для %CV)."""
    if not (value > 0 and math.isfinite(value)):
        return None
    if kind == "s2":
        return value
    if kind == "sd":
        return value ** 2
    if kind == "range":  # (max − min)/4: 95 % нормальных наблюдений в μ ± 2σ (стр. 245)
        return sigma_from_range(0.0, value) ** 2
    if kind == "cv":
        return (value / 100 * mean) ** 2 if mean > 0 else None
    return None


def _args_error(n_treatments: int, design: str, kind: str, delta: float, target: float,
                alternative: str) -> str | None:
    """Текст ошибки входа или None."""
    if n_treatments < 2:
        return "Нужно хотя бы 2 варианта"
    if design not in DESIGNS or kind not in KINDS or alternative not in _ALTERNATIVES:
        return "Неизвестный план опыта, способ задать вариацию или вид гипотезы"
    if not (delta > 0 and 0 < target < 1):
        return "Задай разность δ > 0 и целевую мощность в (0, 1)"
    if design == "latin_square" and n_treatments < 3:
        return "Латинскому квадрату нужно не меньше 3 вариантов"
    return None


def _refuse(result: StatResult, code: str, text: str) -> StatResult:
    result.add_warning(code, text, Severity.ERROR)
    return result


def replication_plan(n_treatments: int = 4, design: str = "crd", variation_kind: str = "s2",
                     variation: float = 0.0, mean: float = 0.0, variation_worst: float = 0.0,
                     delta: float = 0.0, alpha: float = 0.05, target_power: float = 0.8,
                     alternative: str = "two-sided", n_max: int = 30) -> StatResult:
    """Сколько повторностей нужно, чтобы LSD ≤ δ и мощность ≥ цели, при заданной вариации."""
    result = StatResult(method="replication_plan")
    t = int(n_treatments)
    if (error := _args_error(t, design, variation_kind, delta, target_power, alternative)):
        return _refuse(result, "plan_invalid", error)
    s2 = background_s2(variation_kind, variation, mean)
    if s2 is None:
        return _refuse(result, "plan_no_variation", "Задай фоновую вариацию > 0 (для %CV — и среднее > 0)")
    rows = replication_table(s2, t, delta, alpha, design, max(int(n_max), 2), alternative)
    fit = {"means": [mean if mean > 0 else math.nan], "n": [1]}
    _fill_planning(rows, fit, s2, delta, target_power, result)
    _drop_nan(result)
    result.statistics["n_recommended"] = _recommended_n(rows, delta, target_power)
    result.parameters.update({"design": design, "n_treatments": t, "delta": delta,
                              "target_power": target_power, "alternative": alternative,
                              "variation_kind": variation_kind, "variation": variation, "s2_source": "given"})
    _worst_case(result, rows, t, design, variation_kind, variation_worst, mean, delta, alpha,
                target_power, alternative, n_max)
    return result


def _drop_nan(result: StatResult) -> None:
    """Без среднего %CV и доля LSD от среднего не считаются — не показывать NaN."""
    for key in ("grand_mean", "cv_pct"):
        if not math.isfinite(result.statistics.get(key, 0.0) or 0.0):
            result.statistics.pop(key, None)
    for row in result.parameters["replication_table"]:
        frac = row.get("lsd_fraction_of_mean")
        if frac is None or not math.isfinite(frac):
            row.pop("lsd_fraction_of_mean", None)


def _worst_case(result: StatResult, rows: list[dict], t: int, design: str, kind: str, value: float,
                mean: float, delta: float, alpha: float, target: float, alternative: str,
                n_max: int) -> None:
    """Неблагоприятный сценарий вариации: n для него и предупреждение, если цель не достигнута."""
    s2_worst = background_s2(kind, value, mean) if value > 0 else None
    if s2_worst is None:
        return
    worst = replication_table(s2_worst, t, delta, alpha, design, max(int(n_max), 2), alternative)
    n = _recommended_n(worst, delta, target)
    result.statistics.update({"s2_worst": s2_worst, "n_recommended_worst": n})
    result.parameters["replication_table_worst"] = worst
    if n is None:
        result.add_warning("plan_worst_unreached", "При неблагоприятной вариации цель не достигается "
                           f"до n = {worst[-1]['n'] if worst else n_max}.", Severity.INFO,
                           params={"n_max": worst[-1]["n"] if worst else n_max})
