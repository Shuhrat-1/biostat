"""ICC: согласие числовых измерений одних и тех же объектов (решение 22.12.2026, этап 5).

Модель: y_ij = μ + s_i + r_j + e_ij — объект, наблюдатель (прибор, лаборатория), ошибка. ICC — доля
разброса, которую дают сами объекты [предл.: Shrout & Fleiss 1979; McGraw & Wong 1996]:

- agreement, ICC(A): σ²s / (σ²s + σ²r + σ²e) — постоянный сдвиг прибора считается ошибкой;
- consistency, ICC(C): σ²s / (σ²s + σ²e) — сдвиг прощается, важен порядок объектов;
- oneway, ICC(1): кто измерял, неизвестно или у каждого объекта свой наблюдатель;
- для среднего k измерений — те же дроби с ошибкой, делённой на k.

ДИ — по F, у ICC(A) число степеней свободы по Саттертуэйту [предл.: McGraw & Wong 1996].
Ошибка измерения SEM = √(ошибка) и наименьшее заметное изменение 1.96·√2·SEM [предл.: Weir 2005].
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from core.report.schema import Severity, StatResult
from core.stats.levels import natural_key
from core.validation import column_names as names
from core.validation.types import is_missing, parse_number

KINDS = ("agreement", "consistency", "oneway")
TARGETS = (0.75, 0.9)  # «хорошее» и «отличное» согласие [предл.: Koo & Li 2016]

_FEW_RATERS = 5  # меньше при заметном сдвиге — ДИ ICC(A) узок: в имитации 72–88% вместо 95% (tests/test_icc.py) [BioStat]


class _Refusal(Exception):
    """Данных или колонок не хватает: код и текст сообщения вместо расчёта."""

    def __init__(self, code: str, text: str, params: dict | None = None) -> None:
        super().__init__(text)
        self.code, self.params = code, params


def icc(table: Any, value: str | None = None, subject: str | None = None, rater: str | None = None,
        measures: str = "", kind: str = "agreement", alpha: float = 0.05) -> StatResult:
    """measures — колонки измерений (по одной на наблюдателя); value, subject, rater — длинная таблица."""
    if kind not in KINDS:
        raise ValueError(f"kind ∈ {KINDS}")
    result = StatResult(method="icc")
    try:
        y, objects, raters, columns = _long(table, value, subject, rater, kind) if value else _wide(table, measures)
    except _Refusal as stop:
        result.add_warning(stop.code, str(stop), Severity.ERROR, params=stop.params)
        return result
    full = np.isfinite(y).all(axis=1)
    result.parameters.update({"alpha": alpha, "kind": kind, "raters": raters, "columns": columns, "k": y.shape[1]})
    result.n = int(full.sum())
    if not full.all():
        result.add_warning("icc_incomplete", f"Объектов с неполным набором измерений: {int((~full).sum())}, исключены",
                           Severity.WARNING, params={"n": int((~full).sum())})
    y, objects = y[full], [o for o, ok in zip(objects, full) if ok]
    if len(y) < 3:
        result.add_warning("icc_few_objects", f"Объектов с полным набором измерений {len(y)}: нужно не меньше трёх",
                           Severity.ERROR, params={"n": len(y)})
        return result
    _fill(result, y, objects, raters, kind, alpha)
    return result


# --- Данные ---------------------------------------------------------------------------


def _numbers(table: Any, column: str) -> list[float]:
    decimal = table.dialect.decimal
    parsed = [None if is_missing(v) else parse_number(v, decimal) for v in table.column_values(column)]
    return [np.nan if v is None else float(v) for v in parsed]


def _wide(table: Any, measures: str) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """Строка — объект, колонка — наблюдатель; пусто — колонки с именами наблюдателей и приборов."""
    from core.stats.batch import _responses

    used = _responses(table, measures, set()) if measures.strip() else [c for c in table.header if names.is_rater(c)]
    if len(used) < 2:
        raise _Refusal("icc_choose", "Выберите хотя бы две колонки измерений или назначьте колонки значения и объекта")
    y = np.column_stack([_numbers(table, c) for c in used])
    seen = np.isfinite(y).any(axis=1)  # пустые строки файла — не объекты
    return y[seen], [str(i + 1) for i in np.flatnonzero(seen)], used, used


def _long(table: Any, value: str, subject: str | None, rater: str | None, kind: str
          ) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    """Строка — одно измерение → таблица объект × наблюдатель (без наблюдателя — по порядку строк)."""
    if not subject:
        raise _Refusal("icc_need_subject", "Назначьте колонку объекта: у каждого объекта несколько измерений")
    if not rater and kind != "oneway":
        raise _Refusal("icc_need_rater", "Назначьте колонку наблюдателя или выберите вид «кто измерял, неизвестно»")
    frame = pd.DataFrame({"y": _numbers(table, value), "s": table.column_values(subject)})
    frame["r"] = table.column_values(rater) if rater else ""
    keep = [np.isfinite(v) and not is_missing(s) and (not rater or not is_missing(r))
            for v, s, r in zip(frame["y"], frame["s"], frame["r"])]
    frame = frame[keep]
    if not rater:
        frame["r"] = (frame.groupby("s", sort=False).cumcount() + 1).astype(str)
    if frame.duplicated(["s", "r"]).any():
        s, r = frame.loc[frame.duplicated(["s", "r"]), ["s", "r"]].iloc[0]
        raise _Refusal("icc_replicates", f"Несколько измерений объекта «{s}» одним наблюдателем «{r}»",
                       {"s": str(s), "r": str(r)})
    wide = frame.pivot(index="s", columns="r", values="y")
    wide = wide.loc[sorted(wide.index, key=natural_key), sorted(wide.columns, key=natural_key)]
    if wide.shape[1] < 2:
        raise _Refusal("icc_one_rater", "На объект приходится одно измерение: согласие не с чем сравнить")
    return wide.to_numpy(float), list(wide.index), list(wide.columns), [c for c in (value, subject, rater) if c]


# --- Расчёт ---------------------------------------------------------------------------


def mean_squares(y: np.ndarray) -> dict:
    """Средние квадраты: ms_s — объекты, ms_r — наблюдатели, ms_e — остаток, ms_w — внутри объектов."""
    n, k = y.shape
    grand, rows, cols = y.mean(), y.mean(axis=1), y.mean(axis=0)
    within = float(np.sum((y - rows[:, None]) ** 2))
    error = float(np.sum((y - rows[:, None] - cols + grand) ** 2))
    return {"n": n, "k": k, "ms_s": k * float(np.sum((rows - grand) ** 2)) / (n - 1), "ms_r": n * float(np.sum((cols - grand) ** 2)) / (k - 1),
            "ms_e": error / ((n - 1) * (k - 1)), "ms_w": within / (n * (k - 1))}


def estimate(m: dict, kind: str, alpha: float) -> dict:
    """ICC одного измерения и среднего k с ДИ; F — тест «ICC = 0»."""
    n, k, s, r = m["n"], m["k"], m["ms_s"], m["ms_r"]
    e, df2 = (m["ms_w"], n * (k - 1)) if kind == "oneway" else (m["ms_e"], (n - 1) * (k - 1))
    f = s / e
    if kind == "agreement":
        value = (s - e) / (s + (k - 1) * e + k * (r - e) / n)
        low, high = _agreement_interval(m, value, alpha)
    else:
        value = (f - 1) / (f + k - 1)
        low, high = ((g - 1) / (g + k - 1) for g in (f / stats.f.isf(alpha / 2, n - 1, df2), f * stats.f.isf(alpha / 2, df2, n - 1)))
    mean = [_of_mean(v, k) for v in (value, low, high)]
    return {"icc": value, "ci_lower": low, "ci_upper": high, "icc_mean": mean[0], "mean_lower": mean[1], "mean_upper": mean[2],
            "f": f, "df1": n - 1, "df2": df2, "p": float(stats.f.sf(f, n - 1, df2))}


def _agreement_interval(m: dict, value: float, alpha: float) -> tuple[float, float]:
    n, k, s, r, e = (m[key] for key in ("n", "k", "ms_s", "ms_r", "ms_e"))
    a = k * value / (n * (1 - value))
    b = 1 + k * value * (n - 1) / (n * (1 - value))
    v = (a * r + b * e) ** 2 / ((a * r) ** 2 / (k - 1) + (b * e) ** 2 / ((n - 1) * (k - 1)))
    rest = k * r + (k * n - k - n) * e
    low, high = stats.f.isf(alpha / 2, n - 1, v), stats.f.isf(alpha / 2, v, n - 1)
    return float(n * (s - low * e) / (low * rest + n * s)), float(n * (high * s - e) / (rest + n * high * s))


def _of_mean(value: float, k: float) -> float | None:
    """Надёжность среднего k измерений — формула Спирмена–Брауна; None — ICC отрицателен настолько, что её нет."""
    base = 1 + (k - 1) * value
    return k * value / base if base > 1e-12 else None


def needed(value: float, target: float) -> int | None:
    """Сколько измерений усреднить, чтобы ICC среднего достиг target."""
    return None if value <= 0 else max(1, int(np.ceil(target * (1 - value) / (value * (1 - target)) - 1e-9)))


# --- Результат ----------------------------------------------------------------------------


def _fill(result: StatResult, y: np.ndarray, objects: list[str], raters: list[str], kind: str, alpha: float) -> None:
    m, par = mean_squares(y), result.parameters
    noise = m["ms_w"] if kind == "oneway" else m["ms_e"]
    if m["ms_s"] <= 0 or noise <= 1e-12 * m["ms_s"]:
        code = "icc_no_spread" if m["ms_s"] <= 1e-12 * max(noise, 1e-300) else "icc_no_error"
        result.add_warning(code, "Все объекты одинаковы" if code == "icc_no_spread" else "Измерения совпадают без ошибки",
                           Severity.ERROR)
        return
    kinds = ("oneway",) if kind == "oneway" else ("agreement", "consistency")
    par["types"] = [{"type": t} | estimate(m, t, alpha) for t in kinds]
    main = next(t for t in par["types"] if t["type"] == kind)
    par["components"] = _components(m, kind)
    spread = sum(c["variance"] for c in par["components"] if c["source"] == "error" or (c["source"] == "rater" and kind == "agreement"))
    sem = float(np.sqrt(spread))
    result.p_value = main["p"]
    result.statistics.update({"icc": main["icc"], "icc_mean": main["icc_mean"], "F": main["f"], "df_model": main["df1"], "df": main["df2"],
                              "measurement_error": sem, "smallest_change": float(stats.norm.ppf(1 - alpha / 2) * np.sqrt(2) * sem)})
    par["needed"] = [{"target": t, "measurements": needed(main["icc"], t)} for t in TARGETS]
    if kind != "oneway":
        f = m["ms_r"] / m["ms_e"]
        df = (m["k"] - 1, (m["n"] - 1) * (m["k"] - 1))
        par["rater_test"] = {"f": f, "df1": df[0], "df2": df[1], "p": float(stats.f.sf(f, *df))}
    par["rater_means"] = [{"rater": r, "mean": float(v), "shift": float(v - y.mean())} for r, v in zip(raters, y.mean(axis=0))]
    par["measurements"] = {"objects": objects, "values": y.tolist()}
    _notes(result, main, kind, alpha)


def _components(m: dict, kind: str) -> list[dict]:
    """Дисперсии по средним квадратам; отрицательная — ноль."""
    n, k = m["n"], m["k"]
    noise = m["ms_w"] if kind == "oneway" else m["ms_e"]
    parts = [("object", (m["ms_s"] - noise) / k)]
    if kind != "oneway":
        parts.append(("rater", (m["ms_r"] - noise) / n))
    parts = [(s, max(0.0, v)) for s, v in (*parts, ("error", noise))]
    total = sum(v for _, v in parts)
    return [{"source": s, "variance": float(v), "share": float(v / total)} for s, v in parts]


def _notes(result: StatResult, main: dict, kind: str, alpha: float) -> None:
    par = result.parameters
    if main["icc"] <= 0:
        result.add_warning("icc_negative", "ICC не больше нуля: разброс между объектами не больше ошибки", Severity.WARNING)
    test = par.get("rater_test")
    if kind != "oneway" and test["p"] < alpha:
        shifts = sorted(par["rater_means"], key=lambda r: r["mean"])
        result.add_warning("icc_shift", "Средние наблюдателей различаются: систематический сдвиг", Severity.WARNING,
                           params={"low": shifts[0]["rater"], "high": shifts[-1]["rater"],
                                   "d": float(f"{shifts[-1]['mean'] - shifts[0]['mean']:.3g}")})
        if kind == "agreement" and par["k"] < _FEW_RATERS:
            result.add_warning("icc_few_raters", f"Наблюдателей {par['k']}: ДИ ICC(A) при сдвиге слишком узкий", Severity.WARNING,
                               params={"k": par["k"]})
