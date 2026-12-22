"""Бланд–Альтман: можно ли заменить один способ измерения другим (решение 22.12.2026, этап 5).

d = первый − второй (или отношение, если ошибка растёт с величиной — счёт в логарифмах).

- сдвиг d̄ с ДИ и пределы согласия d̄ ± 1.96·s — там лежат 95% разностей [предл.: Bland & Altman 1986, 1999];
- ДИ самих пределов — точный, через нецентральное t-распределение [предл.: Carkeet 2015];
- несколько пар на объекте: дисперсия между объектами и внутри них, ДИ методом MOVER [предл.: Zou 2013];
- растут ли разность и её разброс с величиной — наклоны d и |остатка| по среднему двух измерений;
- limit — допустимая разница, которую задаёт исследователь: вывод о замене следует из неё, а не из P.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from core.report.schema import Severity, StatResult
from core.validation.types import is_missing, parse_number

SCALES = ("difference", "ratio")
_Z = float(stats.norm.ppf(0.975))
_MIN_N = 4  # меньше объектов — наклоны по среднему не оценить


def bland_altman(table: Any, rater_a: str, rater_b: str, unit: str | None = None, scale: str = "difference",
                 limit: str = "", alpha: float = 0.05) -> StatResult:
    """rater_a, rater_b — два способа измерения; unit — объект, если пар на нём несколько; limit — допустимая разница
    (в единицах измерения, для отношения — в процентах)."""
    if scale not in SCALES:
        raise ValueError(f"scale ∈ {SCALES}")
    if rater_a == rater_b:
        raise ValueError("Выберите две разные колонки: по одной на способ измерения")
    allowed = parse_number(str(limit).replace(",", "."), ".") if str(limit).strip() else None
    if str(limit).strip() and (allowed is None or allowed <= 0):
        raise ValueError(f"Допустимая разница «{limit}» должна быть числом больше нуля")
    result = StatResult(method="bland_altman")
    frame = _frame(table, rater_a, rater_b, unit)
    result.n = len(frame)
    result.parameters.update({"alpha": alpha, "scale": scale, "first": rater_a, "second": rater_b, "limit": allowed})
    if not _enough(frame, scale, result):
        return result
    a, b = frame["a"].to_numpy(), frame["b"].to_numpy()
    if scale == "ratio":
        a, b = np.log(a), np.log(b)
    frame["d"], frame["m"] = a - b, (a + b) / 2
    spread = _repeated(frame, alpha) if frame["s"].duplicated().any() else _single(frame["d"].to_numpy(), alpha)
    if spread["sd"] <= 1e-12 * max(1.0, float(np.abs(a).max())):
        result.add_warning("ba_no_spread", "Разность у всех объектов одна и та же", Severity.ERROR)
        return result
    _fill(result, frame, spread, alpha)
    return result


def _frame(table: Any, first: str, second: str, unit: str | None) -> pd.DataFrame:
    """Полные пары; s — объект (без колонки объекта каждая строка — свой)."""
    decimal = table.dialect.decimal
    columns = {}
    for key, column in (("a", first), ("b", second)):
        cells = [None if is_missing(v) else parse_number(v, decimal) for v in table.column_values(column)]
        columns[key] = [np.nan if v is None else float(v) for v in cells]
    frame = pd.DataFrame(columns)
    units = table.column_values(unit) if unit else [str(i + 1) for i in range(len(frame))]
    frame["s"] = ["" if is_missing(v) else str(v) for v in units]
    keep = np.isfinite(frame["a"]) & np.isfinite(frame["b"]) & (frame["s"] != "")
    return frame[keep].reset_index(drop=True)


def _enough(frame: pd.DataFrame, scale: str, result: StatResult) -> bool:
    if (n := frame["s"].nunique()) < _MIN_N:
        result.add_warning("ba_few", f"Объектов с двумя измерениями {n}: нужно не меньше {_MIN_N}", Severity.ERROR,
                           params={"n": n, "min": _MIN_N})
        return False
    if scale == "ratio" and (bad := int((frame[["a", "b"]] <= 0).any(axis=1).sum())):
        result.add_warning("ba_not_positive", f"Измерений не больше нуля: {bad}, отношения не посчитать", Severity.ERROR,
                           params={"n": bad})
        return False
    return True


# --- Сдвиг и пределы ----------------------------------------------------------------------


def _single(d: np.ndarray, alpha: float) -> dict:
    """Одна пара на объекте: ДИ пределов — квантили нецентрального t (точные при нормальных разностях)."""
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    half = stats.t.ppf(1 - alpha / 2, n - 1) * sd / np.sqrt(n)
    near, far = (float(stats.nct.ppf(p, n - 1, _Z * np.sqrt(n))) * sd / np.sqrt(n) for p in (alpha / 2, 1 - alpha / 2))
    return {"n": n, "bias": mean, "se": sd / np.sqrt(n), "bias_ci": (mean - half, mean + half), "sd": sd,
            "lower": mean - _Z * sd, "upper": mean + _Z * sd, "lower_ci": (mean - far, mean - near), "upper_ci": (mean + near, mean + far)}


def _repeated(frame: pd.DataFrame, alpha: float) -> dict:
    """Несколько пар на объекте: s² = s²(средних объектов) + (1 − 1/m_h)·s²(внутри), ДИ — MOVER [предл.: Zou 2013]."""
    groups = frame.groupby("s", sort=False)["d"]
    means, sizes = groups.mean().to_numpy(), groups.size().to_numpy()
    n, total = len(means), len(frame)
    within = float(((frame["d"] - groups.transform("mean")) ** 2).sum()) / (total - n)
    part = 1 - float(np.mean(1 / sizes))
    between = float(means.var(ddof=1))
    var = between + part * within

    def side(p: float) -> float:
        """Граница дисперсии суммы: отклонения границ двух слагаемых складываются как квадраты."""
        gaps = [between * (1 - (n - 1) / stats.chi2.ppf(p, n - 1)), part * within * (1 - (total - n) / stats.chi2.ppf(p, total - n))]
        return float(np.hypot(*gaps))

    low_var, high_var = max(0.0, var - side(1 - alpha / 2)), var + side(alpha / 2)
    mean, sd, se = float(means.mean()), float(np.sqrt(var)), float(np.sqrt(between / n))
    half = float(stats.t.ppf(1 - alpha / 2, n - 1)) * se
    near = _Z * sd - np.hypot(half, _Z * (sd - np.sqrt(low_var)))
    far = _Z * sd + np.hypot(half, _Z * (np.sqrt(high_var) - sd))
    return {"n": n, "bias": mean, "se": se, "bias_ci": (mean - half, mean + half), "sd": sd, "lower": mean - _Z * sd, "upper": mean + _Z * sd,
            "lower_ci": (float(mean - far), float(mean - near)), "upper_ci": (float(mean + near), float(mean + far)),
            "within_sd": float(np.sqrt(within)), "between_sd": float(np.sqrt(max(0.0, between - within * float(np.mean(1 / sizes)))))}


def slope(x: np.ndarray, y: np.ndarray, alpha: float) -> dict | None:
    """Наклон y по x с ДИ и P; None — x не меняется."""
    n = len(x)
    if np.ptp(x) <= 1e-12 * max(1.0, float(np.abs(x).max())):
        return None
    fit = stats.linregress(x, y)
    half = float(stats.t.ppf(1 - alpha / 2, n - 2)) * fit.stderr
    return {"slope": float(fit.slope), "intercept": float(fit.intercept), "ci_lower": float(fit.slope - half),
            "ci_upper": float(fit.slope + half), "p": float(fit.pvalue)}


# --- Результат ----------------------------------------------------------------------------


def _fill(result: StatResult, frame: pd.DataFrame, s: dict, alpha: float) -> None:
    par, ratio = result.parameters, result.parameters["scale"] == "ratio"
    back = np.exp if ratio else (lambda v: v)
    rows = [("bias", s["bias"], s["bias_ci"]), ("lower", s["lower"], s["lower_ci"]), ("upper", s["upper"], s["upper_ci"])]
    par["limits"] = [{"line": k, "estimate": float(back(v)), "ci_lower": float(back(ci[0])), "ci_upper": float(back(ci[1]))}
                     for k, v, ci in rows]
    t = s["bias"] / s["se"] if s["se"] > 0 else np.inf * np.sign(s["bias"])
    result.p_value = float(2 * stats.t.sf(abs(t), s["n"] - 1))
    result.statistics.update({"bias": par["limits"][0]["estimate"], "loa_lower": par["limits"][1]["estimate"],
                              "loa_upper": par["limits"][2]["estimate"], "sd_difference": s["sd"], "t": float(t), "df": s["n"] - 1})
    par["objects"] = s["n"]
    if "within_sd" in s:
        par["repeats"] = {"within_sd": s["within_sd"], "between_sd": s["between_sd"]}
    inside = ((frame["d"] >= s["lower"]) & (frame["d"] <= s["upper"])).sum()
    par["inside"] = int(inside)
    par["correlation"] = float(np.corrcoef(frame["a"], frame["b"])[0, 1]) if min(np.ptp(frame["a"]), np.ptp(frame["b"])) > 0 else None
    means = frame.groupby("s", sort=False)[["d", "m"]].mean()  # проверки — по объектам: повторы не независимы
    d, m = means["d"].to_numpy(), means["m"].to_numpy()
    if trend := slope(m, d, alpha):
        par["trend"] = trend
        rest = np.abs(d - trend["intercept"] - trend["slope"] * m)
        par["spread_trend"] = slope(m, rest, alpha)
    par["normality_p"] = float(stats.shapiro(d).pvalue) if np.ptp(d) > 0 and len(d) <= 5000 else None
    if par["limit"] is not None:
        par["verdict"] = _verdict(par["limits"], par["limit"], ratio)
    par["points"] = {"mean": back(frame["m"]).tolist(), "difference": back(frame["d"]).tolist(), "first": frame["a"].tolist(),
                     "second": frame["b"].tolist(), "unit": frame["s"].tolist()}
    _notes(result, frame, alpha)


def _verdict(limits: list[dict], limit: float, ratio: bool) -> dict:
    """yes — оба предела с ДИ внутри допуска; no — хоть один предел снаружи; unclear — внутри, но ДИ выходит."""
    low, high = (1 / (1 + limit / 100), 1 + limit / 100) if ratio else (-limit, limit)
    lower, upper = limits[1], limits[2]
    if lower["ci_lower"] >= low and upper["ci_upper"] <= high:
        answer = "yes"
    else:
        answer = "no" if lower["estimate"] < low or upper["estimate"] > high else "unclear"
    return {"answer": answer, "allowed_lower": low, "allowed_upper": high}


def _notes(result: StatResult, frame: pd.DataFrame, alpha: float) -> None:
    par, difference = result.parameters, result.parameters["scale"] == "difference"
    trend, spread = par.get("trend"), par.get("spread_trend")
    wider = spread is not None and spread["p"] < alpha and spread["slope"] > 0
    if wider and difference and (frame[["a", "b"]] > 0).all(axis=None):
        result.add_warning("ba_spread_ratio", "Разброс разностей растёт с величиной: возьмите отношение", Severity.WARNING,
                           params={"p": float(f"{spread['p']:.3g}")})
    elif spread is not None and spread["p"] < alpha:
        result.add_warning("ba_spread", "Разброс разностей меняется с величиной: пределы одни на весь диапазон неточны",
                           Severity.WARNING, params={"p": float(f"{spread['p']:.3g}")})
    if trend is not None and trend["p"] < alpha:
        result.add_warning("ba_trend", "Сдвиг меняется с величиной", Severity.WARNING, params={"p": float(f"{trend['p']:.3g}")})
    if par["normality_p"] is not None and par["normality_p"] < 0.05:
        result.add_warning("ba_not_normal", "Разности не похожи на нормальные: пределы могут не содержать 95% из них", Severity.WARNING,
                           params={"p": float(f"{par['normality_p']:.3g}"), "k": par["inside"], "n": result.n})
    if par["limit"] is None:
        result.add_warning("ba_no_limit", "Допустимая разница не задана: о замене решайте сами по пределам согласия", Severity.INFO)
