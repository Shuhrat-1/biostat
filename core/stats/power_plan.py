"""Повторность без пилотных данных: фоновая вариация задана числом (гл. 10).

``split_plot_plan`` — то же для split-plot: мощность четырёх сравнений (Example 10.2).

Фоновая вариация — одним из способов: s², SD, %CV со средним, размах (max − min)/4
(стр. 245). Таблица n = 2…n_max — та же, что у расчёта по пилоту (Tables 10.1, 10.3).
Второе значение вариации — неблагоприятный сценарий: повторность сильно зависит
от s² (Example 10.1A, s² от 50 до 100), поэтому итог даёт n для обоих значений.
"""

from __future__ import annotations

import math

from core.report.schema import Severity, StatResult
from core.stats.power import (DESIGNS, MIN_RESIDUAL_DF, _ALTERNATIVES, _fill_planning,
                              _recommended_n, power_t, replication_table, sigma_from_range,
                              split_plot_power)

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


# --- Split-plot без пилотных данных (Example 10.2, стр. 250–252) ----------------

SPLIT_COMPARISONS = ("a_in_b", "a", "b", "b_in_a")


def split_plot_rows(s2: float, sigma2_w: float, t_a: int, t_b: int, delta: float,
                    alpha: float, n_max: int) -> list[dict]:
    """Строки m = 2…n_max: SED, df и мощность четырёх сравнений split-plot.

    MS делянок = s² + t_B·σ²_W (стр. 251). A внутри B и главный A — по ядру книги
    (Table 10.4, df Саттертуэйта); B главный и B внутри A — остаток поделянок:
    SED = √(2s²/(t_A·m)) и √(2s²/m), df = t_A(t_B − 1)(m − 1).
    """
    rows = []
    for m in range(2, n_max + 1):
        wp = split_plot_power(s2, s2 + t_b * sigma2_w, t_a, t_b, m, delta, alpha)
        res_df = t_a * (t_b - 1) * (m - 1)
        cells = {"a_in_b": wp["within_b"], "a": wp["main_a"],
                 "b": _residual_cell(s2 / (t_a * m), res_df, delta, alpha),
                 "b_in_a": _residual_cell(s2 / m, res_df, delta, alpha)}
        row: dict = {"m": m}
        for key in SPLIT_COMPARISONS:
            row.update({f"{key}_sed": cells[key]["sed"], f"{key}_df": float(cells[key]["df"]),
                        f"{key}_power": cells[key]["power"]})
        rows.append(row)
    return rows


def _residual_cell(var_mean: float, df: int, delta: float, alpha: float) -> dict:
    """Сравнение по остатку поделянок: SED = √(2·дисперсия среднего)."""
    sed = math.sqrt(2 * var_mean)
    return {"sed": sed, "df": df, "power": power_t(delta, sed, df, alpha)}


def split_plot_plan(n_a: int = 3, n_b: int = 4, variation_kind: str = "s2",
                    variation: float = 0.0, mean: float = 0.0, sigma2_w: float = 0.0,
                    delta: float = 0.0, alpha: float = 0.05, target_power: float = 0.8,
                    n_max: int = 20) -> StatResult:
    """Сколько повторностей (блоков) нужно в split-plot: мощность четырёх сравнений."""
    result = StatResult(method="split_plot_plan")
    t_a, t_b = int(n_a), int(n_b)
    error = _split_args_error(t_a, t_b, variation_kind, sigma2_w, delta, target_power)
    if error:
        return _refuse(result, "plan_invalid", error)
    s2 = background_s2(variation_kind, variation, mean)
    if s2 is None:
        return _refuse(result, "plan_no_variation", "Задай фоновую вариацию > 0 (для %CV — и среднее > 0)")
    rows = split_plot_rows(s2, sigma2_w, t_a, t_b, delta, alpha, max(int(n_max), 2))
    result.parameters.update({"split_plot_table": rows, "n_a": t_a, "n_b": t_b, "delta": delta,
                              "target_power": target_power, "variation_kind": variation_kind,
                              "variation": variation, "sigma2_w": sigma2_w})
    result.statistics.update({"s2_planning": s2, "ms_whole_plot": s2 + t_b * sigma2_w})
    for key in SPLIT_COMPARISONS:
        result.statistics[f"m_{key}"] = next(
            (r["m"] for r in rows if r[f"{key}_power"] >= target_power), None)
    _split_notes(result, rows, t_a)
    return result


def _split_args_error(t_a: int, t_b: int, kind: str, sigma2_w: float, delta: float,
                      target: float) -> str | None:
    """Текст ошибки входа или None."""
    if t_a < 2 or t_b < 2:
        return "Нужно хотя бы 2 уровня каждого фактора"
    if kind not in KINDS:
        return "Неизвестный способ задать вариацию"
    if not (sigma2_w >= 0 and math.isfinite(sigma2_w)):
        return "Вариация между делянками σ²_W не может быть отрицательной"
    if not (delta > 0 and 0 < target < 1):
        return "Задай разность δ > 0 и целевую мощность в (0, 1)"
    return None


def _split_notes(result: StatResult, rows: list[dict], t_a: int) -> None:
    """Цель не достигнута; у главного A мало df делянок при найденном m (стр. 245)."""
    unreached = [k for k in SPLIT_COMPARISONS if result.statistics[f"m_{k}"] is None]
    if unreached:
        result.add_warning("split_power_not_reached",
                           f"Целевая мощность не достигнута до m = {rows[-1]['m']} для сравнений:"
                           f" {', '.join(unreached)}.",
                           Severity.INFO, params={"n_max": rows[-1]["m"], "which": ", ".join(unreached)})
    m_a = result.statistics["m_a"]
    if m_a is not None and (t_a - 1) * (m_a - 1) < MIN_RESIDUAL_DF:
        result.add_warning("split_few_wp_df",
                           f"У главного фактора A при m = {m_a} всего {(t_a - 1) * (m_a - 1)} df"
                           " делянок: s² делянок оценится неточно (правило 10–20 df).", Severity.INFO,
                           params={"m": m_a, "df": (t_a - 1) * (m_a - 1)})
