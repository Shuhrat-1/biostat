"""Регрессия с автокорреляцией AR(1) и тест Дарбина–Уотсона (решение 22.12.2026, этап 5).

Наблюдения, идущие подряд, похожи: ошибка держит долю ρ предыдущей. Обычная регрессия этого не
видит, занижает SE и находит тренды, которых нет. Здесь corr(eᵢ, eⱼ) = ρ^|tᵢ − tⱼ| внутри ряда,
обобщённый МНК, ρ — по REML, как ``nlme::gls(correlation = corAR1())`` в R
[предл.: Pinheiro & Bates 2000].

- промежутки: наименьший шаг времени — единица; пропущенные моменты дают ρ², ρ³…; если промежутки не
  кратны шагу, модель непрерывная (CAR(1), ρ ≥ 0) [предл.: Jones 1993];
- тест ρ = 0 — отношение правдоподобия REML; ДИ ρ — профильный;
- Дарбин–Уотсон — по остаткам обычной регрессии, P точный: распределение отношения квадратичных форм
  [предл.: Durbin & Watson 1950; Imhof 1961];
- остаток после учёта ρ проверяет Льюнг–Бокс [предл.: Ljung & Box 1978].
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats

from core.report.schema import Severity, StatResult
from core.stats.levels import natural_key
from core.stats.multiple_regression import dependent_groups
from core.validation import column_names
from core.validation.types import is_missing, parse_number

_MIN_N = 15  # наблюдений меньше — ρ и DW почти случайны (аудит 01-07) [BioStat]
_MIN_EFFECTIVE = 15  # независимых наблюдений меньше — P занижены: при ρ = 0.6 и n = 40 ошибка 9% вместо 5% [BioStat]
_NEAR_ONE = 0.9  # ρ выше — ряд почти блуждает, тренд от него не отличить [BioStat]
_MAX_EXACT = 1500  # наблюдений больше — P Дарбина–Уотсона нормальным приближением: собственные числа n × n
_EDGE = 1 - 1e-6
_DATE_FORMATS = ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%Y/%m/%d", "%Y.%m.%d", "%d.%m.%y")


@dataclass
class Series:
    """Данные модели, упорядоченные по ряду и времени; gap — шаг до предыдущего (NaN у первого)."""

    y: np.ndarray
    x: np.ndarray
    gap: np.ndarray
    names: list[str]
    terms: list[tuple[str, list[int]]]
    regular: bool
    shift: np.ndarray | None = None  # средние, вычтенные из колонок x: 45 026-й день иначе неотличим от единицы


def serial_regression(table: Any, value: str, time: str | None = None, group: str | None = None, unit: str | None = None,
                      covariates: str = "", trend: str = "linear", reference: str = "", alpha: float = 0.05) -> StatResult:
    """value — отклик, time — порядок (число или дата), unit — ряд, group — фактор, covariates — числовые."""
    from core.stats.batch import _responses

    if trend not in ("linear", "none"):
        raise ValueError("trend ∈ ('linear', 'none')")
    result = StatResult(method="serial_regression")
    names = _responses(table, covariates, {value, time, group, unit}) if covariates.strip() else []
    frame = _frame(table, value, time, {"group": group, "unit": unit}, names, result)
    if frame is None:
        return result
    levels = _levels(frame, group, reference, result)
    data = _series(frame, time if time and trend == "linear" else None, group, levels, names, result)
    if data is None:
        return result
    result.parameters.update({"alpha": alpha, "value_name": value, "time_name": time, "group_name": group,
                              "variables": names, "trend": trend if time else "none", "regular": data.regular,
                              "n_series": int(frame["unit"].nunique()) if unit else 1})
    _fill(result, data, frame, alpha)
    return result


def _refuse(result: StatResult, code: str, text: str, **params) -> None:
    result.add_warning(code, text, Severity.ERROR, params=params)


# --- Данные ---------------------------------------------------------------------------


def _frame(table: Any, value: str, time: str | None, factors: dict[str, str | None], names: list[str],
           result: StatResult) -> pd.DataFrame | None:
    """Полные строки по порядку внутри рядов; None — порядок не определить."""
    frame = pd.DataFrame({"y": table.aligned_numeric([value])[0]})
    keep = np.isfinite(frame["y"]).to_numpy()
    for i, x in enumerate(table.aligned_numeric(names) if names else []):
        frame[f"x{i}"] = x
        keep &= np.isfinite(frame[f"x{i}"]).to_numpy()
    for key, column in factors.items():
        if column:
            frame[key] = ["" if is_missing(v) else str(v).strip() for v in table.column_values(column)]
            keep &= (frame[key] != "").to_numpy()
    if time:
        frame["t"], result.parameters["time_unit"], result.parameters["time_format"] = time_values(table.column_values(time), table.dialect.decimal)
        keep &= np.isfinite(frame["t"]).to_numpy()
    else:
        frame["t"], result.parameters["time_unit"] = np.arange(1, len(frame) + 1, dtype=float), "row"
        result.add_warning("serial_row_order", "Колонка времени не назначена: порядок — по строкам файла", Severity.INFO)
    frame = frame[keep].copy()
    if result.parameters["time_unit"] in ("year", "month", "day") and len(frame):  # даты — от первой из них
        result.parameters["time_origin"] = float(frame["t"].min())
        frame["t"] -= frame["t"].min()
    if "unit" not in frame:
        frame["unit"] = ""
    frame = frame.sort_values(["unit", "t"], kind="stable").reset_index(drop=True)
    if twins := int(frame.duplicated(["unit", "t"]).sum()):
        _refuse(result, "serial_same_time", f"В один момент времени несколько наблюдений: {twins}. Назначьте колонку ряда",
                n=twins)
        return None
    result.n = len(frame)
    return frame


def time_values(cells: list, decimal: str) -> tuple[np.ndarray, str, str]:
    """Время числом, единица (number; даты — day, month при одном числе месяца, year при одном дне года) и запись даты."""
    numbers = [None if is_missing(str(v)) else parse_number(str(v), decimal) for v in cells]
    if any(v is not None for v in numbers):
        return np.array([np.nan if v is None else v for v in numbers], float), "number", ""
    for fmt in _DATE_FORMATS:
        try:
            days = [None if is_missing(str(v)) else datetime.strptime(str(v).strip().split("T")[0].split(" ")[0], fmt)
                    for v in cells]
        except ValueError:
            continue
        return *_date_units(days), fmt
    raise ValueError("Время должно быть числом или датой")


def _date_units(days: list[datetime | None]) -> tuple[np.ndarray, str]:
    known = [d for d in days if d is not None]
    if len({(d.month, d.day) for d in known}) == 1:
        return np.array([np.nan if d is None else d.year for d in days], float), "year"
    if len({d.day for d in known}) == 1:
        return np.array([np.nan if d is None else 12 * d.year + d.month for d in days], float), "month"
    return np.array([np.nan if d is None else d.toordinal() for d in days], float), "day"


def _label(t: float, par: dict) -> float | str:
    """Момент для таблиц: число или дата 2024-03-01, 2024-03, 2024."""
    unit, at = par["time_unit"], int(t + par.get("time_origin", 0))
    if unit == "day":
        return datetime.fromordinal(at).date().isoformat()
    if unit == "month":
        return f"{(at - 1) // 12}-{(at - 1) % 12 + 1:02d}"
    return str(at) if unit == "year" else float(t)


def _levels(frame: pd.DataFrame, group: str | None, reference: str, result: StatResult) -> list[str]:
    """Уровни фактора, первый — опорный: заданный, похожий на контроль или первый по порядку."""
    if not group:
        return []
    levels = sorted(frame["group"].unique(), key=natural_key)
    asked = reference.strip()
    if asked and asked not in levels:
        raise ValueError(f"Группы «{asked}» нет в данных: {', '.join(levels[:10])}")
    first = asked or next((lv for lv in levels if column_names.is_control(lv)), levels[0])
    result.parameters["reference"] = first
    return [first, *(lv for lv in levels if lv != first)]


def _gaps(frame: pd.DataFrame) -> tuple[np.ndarray, bool]:
    """Промежутки внутри рядов в долях наименьшего; regular — все кратны ему."""
    gap = frame.groupby("unit", sort=False)["t"].diff().to_numpy(float)
    known = gap[np.isfinite(gap)]
    if known.size == 0:
        return gap, True
    gap = gap / known.min()
    whole = np.round(gap)
    regular = bool(np.nanmax(np.abs(gap - whole)) < 1e-6)
    return (whole if regular else gap), regular


def _series(frame: pd.DataFrame, trend: str | None, group: str | None, levels: list[str], names: list[str],
            result: StatResult) -> Series | None:
    """Матрица модели; отказ при постоянных и зависимых колонках и нехватке данных."""
    columns = [(f"{lv} − {levels[0]}", (frame["group"] == lv).to_numpy(float)) for lv in levels[1:]]
    terms = [(group, list(range(1, len(levels))))] if len(levels) > 1 else []
    for name, x in ([(trend, frame["t"])] if trend else []) + [(nm, frame[f"x{i}"]) for i, nm in enumerate(names)]:
        terms.append((name, [len(columns) + 1]))
        columns.append((name, x.to_numpy(float)))
    shift = np.array([0.0, *(float(c[1].mean()) if len(c[1]) else 0.0 for c in columns)])
    x = np.column_stack([np.ones(len(frame)), *(c[1] for c in columns)]) - shift
    labels = [c[0] for c in columns]
    if len(frame) < x.shape[1] + 5:
        _refuse(result, "serial_too_short", f"Наблюдений {len(frame)}, коэффициентов {x.shape[1]}: ряд слишком короткий",
                n=len(frame), p=x.shape[1])
        return None
    if groups := dependent_groups(x, labels):
        text = "; ".join(", ".join(g) for g in groups)
        _refuse(result, "perfect_collinearity", f"Переменные линейно зависимы: {text}. Удали "
                "по одной переменной из каждой группы.", groups=text)
        return None
    y = frame["y"].to_numpy(float)
    rest = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    if np.abs(rest).max() < 1e-10 * np.abs(y).max():
        _refuse(result, "serial_no_error", "Модель проходит через все точки: ошибки нет, оценивать нечего")
        return None
    gap, regular = _gaps(frame)
    if not np.isfinite(gap).any():
        _refuse(result, "serial_no_pairs", "В каждом ряду одно наблюдение: соседей нет")
        return None
    return Series(y, x, gap, labels, terms, regular, shift)


# --- Обобщённый МНК -----------------------------------------------------------------------


def whiten(d: Series, rho: float, v: np.ndarray) -> np.ndarray:
    """(vᵢ − ρ^g·vᵢ₋₁) / √(1 − ρ^2g); первое наблюдение ряда — как есть."""
    first = ~np.isfinite(d.gap)
    r = np.where(first, 0.0, _power(rho, np.where(first, 1.0, d.gap)))
    before = np.vstack([np.zeros((1, v.shape[1])), v[:-1]]) if v.ndim == 2 else np.concatenate([[0.0], v[:-1]])
    scale = np.sqrt(1 - r ** 2)
    return (v - r[:, None] * before) / scale[:, None] if v.ndim == 2 else (v - r * before) / scale


def _power(rho: float, gap: np.ndarray) -> np.ndarray:
    return np.sign(rho) ** gap * np.abs(rho) ** gap if rho < 0 else rho ** gap


def gls(d: Series, rho: float) -> dict:
    """Оценки при заданном ρ и REML log L в определении nlme."""
    n, p = d.x.shape
    xw, yw = whiten(d, rho, d.x), whiten(d, rho, d.y)
    q, r = np.linalg.qr(xw)
    beta = np.linalg.solve(r, q.T @ yw)
    resid = yw - xw @ beta
    s2 = float(resid @ resid) / (n - p)
    gap = d.gap[np.isfinite(d.gap)]
    half_det = 0.5 * float(np.sum(np.log1p(-_power(rho, gap) ** 2)))
    loglik = -0.5 * (n - p) * (np.log(2 * np.pi * s2) + 1) - half_det - float(np.sum(np.log(np.abs(np.diag(r)))))
    back = np.eye(p)  # свободный член — при x = 0, а не при среднем x
    back[0] -= d.shift if d.shift is not None else 0.0
    inverse = back @ np.linalg.inv(r)
    return {"rho": rho, "beta": back @ beta, "s2": s2, "cov": s2 * inverse @ inverse.T, "loglik": loglik,
            "white": resid / np.sqrt(s2), "resid": d.y - d.x @ beta}


def fit_ar1(d: Series) -> dict:
    """Максимум REML по ρ: сетка и уточнение; при неравных промежутках ρ ≥ 0."""
    low = -_EDGE if d.regular else 0.0
    grid = np.linspace(low, _EDGE, 81)
    values = [gls(d, r)["loglik"] for r in grid]
    k = int(np.argmax(values))
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    best = optimize.minimize_scalar(lambda r: -gls(d, r)["loglik"], bounds=(a, b), method="bounded", options={"xatol": 1e-11})
    return max((gls(d, float(best.x)), gls(d, float(grid[k]))), key=lambda f: f["loglik"])


def rho_interval(d: Series, fit: dict, alpha: float) -> tuple[float, float]:
    """Профильный ДИ: ρ, у которых 2·(max log L − log L(ρ)) не больше квантиля χ²₁; ±1 или 0 — до края области."""
    drop = stats.chi2.ppf(1 - alpha, 1) / 2

    def gap(r: float) -> float:
        return gls(d, r)["loglik"] - fit["loglik"] + drop

    low = -_EDGE if d.regular else 0.0
    ends = []
    for edge in (low, _EDGE):
        inside = gap(edge) <= 0 and abs(edge - fit["rho"]) > 1e-9
        ends.append(float(optimize.brentq(gap, *sorted((edge, fit["rho"])), xtol=1e-10)) if inside else float(round(edge)))
    return ends[0], ends[1]


# --- Дарбин–Уотсон ---------------------------------------------------------------------------


def durbin_watson(d: Series) -> dict:
    """d по остаткам МНК (разности внутри рядов) и двусторонний P: точный (Имхоф) или нормальный."""
    n, p = d.x.shape
    q, _ = np.linalg.qr(d.x)
    e = d.y - q @ (q.T @ d.y)
    pairs = np.flatnonzero(np.isfinite(d.gap))
    dw = float(np.sum((e[pairs] - e[pairs - 1]) ** 2) / (e @ e))
    if n > _MAX_EXACT:
        below = _dw_normal(dw, q, pairs)
    else:
        a = np.zeros((n, n))
        np.add.at(a, (pairs, pairs), 1.0)
        np.add.at(a, (pairs - 1, pairs - 1), 1.0)
        a[pairs, pairs - 1] = a[pairs - 1, pairs] = -1.0
        m = a - q @ (q.T @ a)
        m = m - (m @ q) @ q.T  # M A M: M — проектор на остатки
        values = np.linalg.eigvalsh((m + m.T) / 2)
        drop = np.argsort(np.abs(values))[:p]  # p нулей — направления X
        below = _imhof(np.delete(values, drop) - dw)
    return {"dw": dw, "p": float(min(1.0, 2 * min(below, 1 - below))), "exact": n <= _MAX_EXACT}


def _dw_normal(dw: float, q: np.ndarray, pairs: np.ndarray) -> float:
    """P(d < dw) по нормальному приближению: tr(MAM) и tr((MAM)²), A = DᵀD — без матрицы n × n."""
    n, p = q.shape
    steps = q[pairs] - q[pairs - 1]  # D·Q
    aq = np.zeros_like(q)
    np.add.at(aq, pairs, steps)
    np.add.at(aq, pairs - 1, -steps)
    diagonal = np.bincount(pairs, minlength=n) + np.bincount(pairs - 1, minlength=n)
    inside = q.T @ aq
    trace = diagonal.sum() - np.trace(inside)
    square = np.sum(diagonal ** 2) + 2 * pairs.size - 2 * np.sum(aq * aq) + np.sum(inside * inside)
    var = 2 * (square - trace ** 2 / (n - p)) / ((n - p) * (n - p + 2))
    return float(stats.norm.cdf((dw - trace / (n - p)) / np.sqrt(var)))


def _imhof(weights: np.ndarray) -> float:
    """P(Σ wᵢ·χ²₁ < 0) численным обращением характеристической функции."""
    w = weights / np.abs(weights).max()

    def f(u: float) -> float:
        return np.sin(0.5 * np.sum(np.arctan(w * u))) / (u * np.exp(0.25 * np.sum(np.log1p((w * u) ** 2))))

    area = sum(integrate.quad(f, lo, hi, limit=400, epsabs=1e-12)[0] for lo, hi in ((1e-12, 1), (1, 10), (10, np.inf)))
    return float(np.clip(0.5 - area / np.pi, 0, 1))


# --- Результат -------------------------------------------------------------------------------


def _fill(result: StatResult, d: Series, frame: pd.DataFrame, alpha: float) -> None:
    n, p = d.x.shape
    fit, plain = fit_ar1(d), gls(d, 0.0)
    chi2 = max(2 * (fit["loglik"] - plain["loglik"]), 0.0)
    low, high = rho_interval(d, fit, alpha)
    dw = durbin_watson(d)
    result.statistics.update({"autocorrelation": fit["rho"], "durbin_watson": dw["dw"], "sigma": float(np.sqrt(fit["s2"])),
                              "n_effective": n * (1 - fit["rho"]) / (1 + fit["rho"]),
                              "loglik": fit["loglik"], "aic": 2 * (p + 2) - 2 * fit["loglik"], "df": n - p})
    result.parameters["autocorrelation"] = {
        "rho": fit["rho"], "ci_lower": low, "ci_upper": high, "chi2": chi2, "p": float(stats.chi2.sf(chi2, 1)),
        "dw": dw["dw"], "dw_p": dw["p"], "dw_exact": dw["exact"]}
    names = ["intercept", *d.names]
    result.parameters["coefficients_table"] = [_coef(nm, j, fit, plain, n - p, alpha) for j, nm in enumerate(names)]
    result.parameters["term_tests"] = [{"term": nm} | _wald(fit, cols, n - p) for nm, cols in d.terms]
    if d.terms:
        whole = _wald(fit, list(range(1, p)), n - p)
        result.p_value = whole["p"]
        result.statistics.update({"F": whole["f"], "df_model": whole["df1"]})
    lags = max(1, min(int(10 * np.log10(n)), n // 4))
    result.parameters["acf"] = {"lags": list(range(1, lags + 1)), "limit": float(stats.norm.ppf(1 - alpha / 2) / np.sqrt(n)),
                                "before": _acf(plain["resid"], d.gap, lags), "after": _acf(fit["white"], d.gap, lags)}
    if frame["unit"].nunique() == 1 and np.nanmax(d.gap) == 1:
        result.parameters["ljung_box"] = _ljung_box(fit["white"], lags)
    result.parameters["fitted_table"] = [
        {**({"unit": u} if frame["unit"].nunique() > 1 else {}), "time": _label(t, result.parameters), "observed": float(y), "fitted": float(y - e), "residual": float(e)}
        for u, t, y, e in zip(frame["unit"], frame["t"], d.y, fit["resid"])]
    _notes(result, d, n, alpha)


def _coef(name: str, j: int, fit: dict, plain: dict, df: int, alpha: float) -> dict:
    """Коэффициент с ДИ (t, n − p) и рядом SE и P обычной регрессии."""
    b, se = float(fit["beta"][j]), float(np.sqrt(fit["cov"][j, j]))
    half, t = stats.t.ppf(1 - alpha / 2, df) * se, b / se
    b0, se0 = float(plain["beta"][j]), float(np.sqrt(plain["cov"][j, j]))
    return {"term": name, "estimate": b, "se": se, "ci_lower": b - half, "ci_upper": b + half, "t": t,
            "p": float(2 * stats.t.sf(abs(t), df)), "ols_estimate": b0, "ols_se": se0, "ols_p": float(2 * stats.t.sf(abs(b0 / se0), df))}


def _wald(fit: dict, cols: list[int], df: int) -> dict:
    b, v = fit["beta"][cols], fit["cov"][np.ix_(cols, cols)]
    f = float(b @ np.linalg.solve(v, b)) / len(cols)
    return {"f": f, "df1": len(cols), "df2": df, "p": float(stats.f.sf(f, len(cols), df))}


def _acf(e: np.ndarray, gap: np.ndarray, lags: int) -> list[float]:
    """Автокорреляция по номеру наблюдения внутри рядов, Σ eᵢeᵢ₋ₖ / Σ e²."""
    series = np.cumsum(~np.isfinite(gap))
    e = e - e.mean()
    return [float(np.sum((e[k:] * e[:-k])[series[k:] == series[:-k]]) / (e @ e)) for k in range(1, lags + 1)]


def _ljung_box(e: np.ndarray, lags: int) -> dict:
    n = len(e)
    r = np.array(_acf(e, np.concatenate([[np.nan], np.ones(n - 1)]), lags))
    q = float(n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1))))
    df = max(lags - 1, 1)
    return {"q": q, "lags": lags, "df": df, "p": float(stats.chi2.sf(q, df))}


def _notes(result: StatResult, d: Series, n: int, alpha: float) -> None:
    par = result.parameters
    auto, box = par["autocorrelation"], par.get("ljung_box")
    if n < _MIN_N:
        result.add_warning("serial_short", f"Наблюдений {n}: по короткому ряду ρ почти не оценить", Severity.WARNING,
                           params={"n": n, "min": _MIN_N})
    if not d.regular:
        result.add_warning("serial_uneven", "Промежутки времени неравные: ρ относится к наименьшему из них", Severity.INFO)
    if auto["rho"] > _NEAR_ONE:
        result.add_warning("serial_near_one", f"ρ = {auto['rho']:.2f}: ряд почти блуждает, тренд от него не отличить",
                           Severity.WARNING, params={"rho": round(auto["rho"], 2)})
    elif n >= _MIN_N and auto["rho"] > 0 and result.statistics["n_effective"] < _MIN_EFFECTIVE:
        result.add_warning("serial_effective", f"Ряд равноценен {result.statistics['n_effective']:.0f} независимым наблюдениям: "
                           "P немного занижены", Severity.WARNING,
                           params={"n": round(result.statistics["n_effective"]), "min": _MIN_EFFECTIVE})
    if auto["p"] >= alpha:
        result.add_warning("serial_not_found", "Автокорреляция не обнаружена", Severity.INFO)
    if box and box["p"] < alpha:
        result.add_warning("serial_left", f"После учёта ρ связь соседних ошибок осталась (Льюнг–Бокс, P = {box['p']:.3g})",
                           Severity.WARNING, params={"p": float(f"{box['p']:.3g}")})
