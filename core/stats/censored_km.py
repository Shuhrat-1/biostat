"""Каплан–Мейер для значений ниже предела обнаружения: без предположения о распределении (22.12.2026).

Цензура слева превращается в цензуру справа, если перевернуть шкалу: t = −y, «меньше 0.05» становится
«больше −0.05» [предл.: Gillespie et al. 2010; Helsel 2012]. На перевёрнутой шкале — обычная оценка
Каплана–Мейера: S(t−) = P(Y ≤ y). Отсюда:

- квантили и ДИ медианы (шкала log(−log)); ниже наименьшего предела кривая ничего не знает, поэтому
  квантиль может быть только «меньше такого-то числа»;
- среднее арифметическое — границы: неразрешённая доля стоит то на нуле, то на наименьшем пределе;
- доля проб выше порога (ПДК) с ДИ;
- группы — тест Пето–Пето или лог-ранг на перевёрнутой шкале (в R — ``NADA::cendiff``), блоки — страты.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.report.schema import Severity, StatResult
from core.stats.censored_data import note_counts, read_censored
from core.stats.levels import natural_key
from core.stats.linear_regression import parse_numbers
from core.stats.survival import CORRECTIONS, TESTS, _pairs, crossing, g_rho_test, km_curve
from core.validation.types import is_missing

_QUANTILES = {"q25": 0.25, "median": 0.5, "q75": 0.75}
_MIN_EXPECTED = 5  # ожидаемых обнаруженных значений в группе меньше — χ² груб [BioStat]


def censored_km(table: Any, value: str, below: str | None = None, group: str | None = None, block: str | None = None,
                lod: str = "", below_value: str = "", thresholds: str = "", rank_test: str = "peto", correction: str = "holm",
                alpha: float = 0.05) -> StatResult:
    """value — отклик («<0.05» или числа), below — признак «ниже предела», thresholds — пороги, block — страты теста."""
    if rank_test not in TESTS or correction not in CORRECTIONS:
        raise ValueError(f"rank_test ∈ {tuple(TESTS)}; correction ∈ {tuple(CORRECTIONS)}")
    result = StatResult(method="censored_km")
    frame = _frame(table, value, below, {"group": group, "block": block}, lod, below_value, result)
    if frame is None:
        return result
    limits = sorted(set(parse_numbers(thresholds))) if thresholds.strip() else []
    levels = sorted(frame["group"].unique(), key=natural_key) if group else [""]
    if not group:
        frame["group"] = ""
    curves = {g: _curve(frame[frame["group"] == g], alpha) for g in levels}
    positive = bool((frame["y"] > 0).all())
    result.parameters.update({
        "alpha": alpha, "rank_test": rank_test, "value_name": value, "group_name": group,
        "groups": [_summary(g, curves[g], positive) for g in levels],
        "curve": [row for g in levels for row in _rows(g, curves[g], group is not None)]})
    if limits:
        result.parameters["above"] = [_above(g, curves[g], v) for g in levels for v in limits]
    if len(levels) > 1:
        _compare(frame, levels, rank_test, correction, result)
    _notes(result)
    return result


def _frame(table: Any, value: str, below: str | None, factors: dict[str, str | None], lod: str, below_value: str,
           result: StatResult) -> pd.DataFrame | None:
    """Полные строки: y, перевёрнутое время, event = обнаружено, группа и блок."""
    data = read_censored(table, value, below, lod, below_value, result)
    if data is None:
        return None
    frame = pd.DataFrame({"y": data.value, "time": -data.value, "event": (~data.below).astype(int)})
    keep = np.isfinite(data.value)
    for key, column in factors.items():
        if column:
            frame[key] = ["" if is_missing(v) else str(v).strip() for v in table.column_values(column)]
            keep &= (frame[key] != "").to_numpy()
    frame = frame[keep].reset_index(drop=True)
    note_counts(result, frame["y"].to_numpy(), frame["event"].to_numpy() == 0, int((~keep).sum()))
    result.n = len(frame)
    if len(frame) < 2 or not frame["event"].any():
        result.add_warning("censored_none_detected", "Ни одного обнаруженного значения: известны только пределы",
                           Severity.ERROR)
        return None
    return frame


# --- Кривая одной группы -----------------------------------------------------------------


def _curve(frame: pd.DataFrame, alpha: float) -> dict[str, np.ndarray]:
    """Кривая на перевёрнутой шкале и доля P(Y ≤ y) с ДИ в каждой точке y = −t."""
    curve = km_curve(frame, alpha)
    for key in ("s", "lower", "upper"):
        curve[f"cdf_{key}"] = np.concatenate([[1.0], curve[key][:-1]])
    return curve | {"y": -curve["t"]}


def _summary(g: str, c: dict, positive: bool) -> dict:
    """Квантили, ДИ медианы и границы среднего; floor — ниже него кривая ничего не знает."""
    out: dict[str, Any] = {"group": g, "n": int(c["n"][0]), "below": int(c["c"].sum()), "share": float(c["c"].sum() / c["n"][0])}
    out |= {key: _flip(crossing(c["t"], c["s"], p)) for key, p in _QUANTILES.items()}
    out |= {"ci_lower": _flip(crossing(c["t"], c["upper"])), "ci_upper": _flip(crossing(c["t"], c["lower"]))}
    mass = c["cdf_s"] - c["s"]
    seen, left = float(mass @ c["y"]), float(c["s"][-1])
    floor = float(c["y"][-1])
    return out | {"floor": floor, "unresolved": left, "mean_high": seen + left * floor,
                  "mean_low": seen if positive or left < 1e-12 else None}


def _flip(t: float | None) -> float | None:
    return None if t is None else 0.0 - t


def _finite(v: float) -> float | None:
    return float(v) if np.isfinite(v) else None


def _rows(g: str, c: dict, named: bool) -> list[dict]:
    """Доля проб не выше y — по возрастанию y; для графика и выгрузки."""
    return [({"group": g} if named else {}) | {
        "value": float(c["y"][i]), "at_most": int(c["n"][i]), "detected": int(c["d"][i]), "below": int(c["c"][i]),
        "cdf": float(c["cdf_s"][i]), "ci_lower": _finite(c["cdf_lower"][i]), "ci_upper": _finite(c["cdf_upper"][i])}
        for i in range(len(c["y"]) - 1, -1, -1)]


def _above(g: str, c: dict, limit: float) -> dict:
    """Доля проб выше порога: 1 − P(Y ≤ порог); ниже наименьшего предела неизвестна, если там есть масса."""
    row = {"group": g, "threshold": limit, "share_above": None, "at_least": None, "ci_lower": None, "ci_upper": None}
    before = int(np.searchsorted(c["t"], -limit, side="left"))  # моментов, где y больше порога
    if before == 0:
        return row | {"share_above": 0.0}
    s, lower, upper = (c[k][before - 1] for k in ("s", "lower", "upper"))
    if limit < c["y"][-1] and s > 1e-12:  # порог ниже всех пределов: известна только граница снизу
        return row | {"at_least": float(1 - s)}
    out = row | {"share_above": float(1 - s)}
    return out if s >= 1 else out | {"ci_lower": _complement(upper), "ci_upper": _complement(lower)}


def _complement(v: float) -> float | None:
    return float(1 - v) if np.isfinite(v) else None


# --- Сравнение групп -----------------------------------------------------------------------


def _compare(frame: pd.DataFrame, levels: list[str], test: str, correction: str, result: StatResult) -> None:
    """Общий тест кривых и пары; O и E — обнаруженные значения с весами теста."""
    whole = g_rho_test(frame, levels, TESTS[test])
    result.p_value = _finite(whole["p"])
    if result.p_value is None:
        result.add_warning("censored_no_comparison", "Сравнить группы нельзя: пределы и значения не пересекаются", Severity.WARNING)
        return
    result.statistics.update({"chi2": whole["chi2"], "df": whole["df"]})
    if "block" in frame:
        result.parameters["n_strata"] = int(frame["block"].nunique())
    plain = whole if test == "logrank" else g_rho_test(frame, levels, 0.0)
    low = [g for g, e in zip(levels, plain["expected"]) if e < _MIN_EXPECTED]
    if low:
        result.add_warning("censored_few_expected", f"Ожидаемых обнаруженных значений меньше {_MIN_EXPECTED}: {', '.join(low)}",
                           Severity.INFO, params={"groups": ", ".join(low), "min": _MIN_EXPECTED})
    if len(levels) > 2:
        result.parameters.update({"pairwise": _pairs(frame, levels, TESTS[test], correction), "correction": correction})


def _notes(result: StatResult) -> None:
    hidden = [g for g in result.parameters["groups"] if g["median"] is None]
    if hidden:
        listed = ", ".join(f"{g['group']}: < {g['floor']:g}" if g["group"] else f"< {g['floor']:g}" for g in hidden)
        result.add_warning("censored_median_hidden", f"Медиана ниже предела обнаружения ({listed})", Severity.INFO,
                           params={"groups": listed})
