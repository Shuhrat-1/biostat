"""Время до события: оценка Каплана–Мейера и лог-ранговый тест (решение 22.12.2026, этап 5).

Наблюдение — время и признак, случилось ли событие (гибель, прорастание, зацветание). Если к
концу наблюдения события не было, время цензурировано справа: известно только, что оно больше.

- S(t) = Π (1 − dᵢ/nᵢ) [предл.: Kaplan & Meier 1958]; SE — по Гринвуду, ДИ — на шкале log(−log S)
  [предл.: Kalbfleisch & Prentice 2002], как ``survfit(conf.type = "log-log")`` в R;
- медиана — наименьшее t, где S(t) ≤ 0.5, её ДИ — там же, где 0.5 пересекают границы ДИ кривой
  [предл.: Brookmeyer & Crowley 1982];
- ограниченное среднее (RMST) — площадь под кривой до общего τ [предл.: Royston & Parmar 2013];
- кривые сравнивает лог-ранг [предл.: Mantel 1966] или тест Пето–Пето с весом S(t−), где важнее
  ранние события; с колонкой блоков тест стратифицированный (суммы O − E и V по блокам).

События и цензура в один момент: цензурированные ещё в группе риска (событие раньше).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from core.report.schema import Severity, StatResult
from core.stats.levels import natural_key
from core.stats.linear_regression import parse_numbers
from core.stats.proportions import _to_float
from core.validation import column_names

TESTS = {"logrank": 0.0, "peto": 1.0}  # степень ρ веса S(t−)^ρ (семейство G-rho)
CORRECTIONS = {"holm": "holm", "bonferroni": "bonferroni", "fdr": "fdr_bh"}
_EVENT_WORDS = frozenset(
    "yes y true t event dead died death failed failure да д истина событие погиб погибла погибло гибель смерть умер "
    "умерла взошло проросло sim s verdadeiro evento morto morta morte obito óbito falha".split())
_NO_EVENT_WORDS = frozenset(
    "no n false f censored alive survived нет н ложь цензура цензурировано жив жива живо выжил выжила выжило "
    "nao não falso censurado vivo viva sobreviveu".split())
_MIN_EXPECTED = 5  # ожидаемых событий в группе меньше — χ² лог-ранга груб [BioStat]


def kaplan_meier(value: list, event: list, group: list | None = None, block: list | None = None,
                 column_names: dict[str, str] | None = None, event_value: str = "", test: str = "logrank",
                 correction: str = "holm", times: str = "", alpha: float = 0.05) -> StatResult:
    """value — время, event — случилось ли событие, group — сравниваемые группы, block — страты теста."""
    if test not in TESTS or correction not in CORRECTIONS:
        raise ValueError(f"test ∈ {tuple(TESTS)}; correction ∈ {tuple(CORRECTIONS)}")
    result = StatResult(method="kaplan_meier")
    names = column_names or {}
    frame = survival_frame(value, event, {"group": group, "block": block}, event_value, names, result)
    if frame is None:
        return result
    moments = _moments(times)
    levels = sorted(frame["group"].unique(), key=natural_key) if group is not None else [""]
    if group is None:
        frame["group"] = ""
    curves = {g: km_curve(frame[frame["group"] == g], alpha) for g in levels}
    tau = float(min(c["t"][-1] for c in curves.values()))
    result.parameters.update({
        "alpha": alpha, "test": test, "time_name": names.get("value", ""), "tau": tau,
        "groups": [_summary(g, curves[g], tau, alpha) for g in levels],
        "survival_table": [row for g in levels for row in _rows(g, curves[g], group is not None)]})
    if moments:
        result.parameters["at_times"] = [_at(g, curves[g], t) for g in levels for t in moments]
    if len(levels) > 1:
        _compare(frame, levels, TESTS[test], correction, result)
    return result


# --- Данные -----------------------------------------------------------------------


def survival_frame(value: list, event: list, factors: dict[str, list | None], event_value: str,
                   names: dict[str, str], result: StatResult) -> pd.DataFrame | None:
    """Строки со временем и событием (1/0); None — данные не подходят, причина в предупреждениях."""
    labels = ["" if v is None else str(v).strip() for v in event]
    frame = pd.DataFrame({"time": _to_float(value), "label": labels,
                          **{k: v for k, v in factors.items() if v is not None}})
    keep = np.isfinite(frame["time"]) & (frame["label"] != "")
    for k in (k for k, v in factors.items() if v is not None):
        keep &= frame[k] != ""
    if dropped := int((~keep).sum()):
        result.add_warning("missing_dropped", f"Удалено строк с пропусками: {dropped}", Severity.INFO)
    frame = frame[keep].reset_index(drop=True)
    if len(frame) < 2:
        return _refuse(result, "survival_no_data", "Нужно хотя бы две строки со временем и признаком события")
    if (frame["time"] < 0).any():
        return _refuse(result, "survival_negative_time", "Время до события не может быть отрицательным")
    level = _event_level(sorted(set(frame["label"]), key=natural_key), event_value, names.get("event", ""), result)
    if level is None:
        return None
    frame["event"] = (frame["label"] == level).astype(int)
    if not frame["event"].any():
        return _refuse(result, "survival_no_events", "Ни одного события: оценивать нечего")
    result.n = len(frame)
    result.statistics.update({"n_events": int(frame["event"].sum()), "n_censored": int((1 - frame["event"]).sum())})
    return frame.drop(columns="label")


def _refuse(result: StatResult, code: str, text: str, **params) -> None:
    result.add_warning(code, text, Severity.ERROR, params=params)


def _event_level(levels: list[str], asked: str, column: str, result: StatResult) -> str | None:
    """Значение колонки события, которое значит «событие случилось»: заданное или однозначное."""
    listed = ", ".join(levels[:6])
    if len(levels) > 2:
        return _refuse(result, "survival_event_levels", f"В колонке события {len(levels)} значений ({listed}), а нужно "
                       "два: событие случилось или нет", k=len(levels), levels=listed)
    if asked.strip():
        found = next((lev for lev in levels if lev.lower() == asked.strip().lower()), None)
        if found is None:
            raise ValueError(f"Значения «{asked}» в колонке события нет: {listed}")
        level = found
    else:
        level = guess_event_level(levels, column)
    if level is None:
        return _refuse(result, "survival_event_unknown", f"По значениям {listed} не понять, какое из них — событие: "
                       "укажите его в параметрах", levels=listed)
    other = ", ".join(lev for lev in levels if lev != level) or "—"
    result.parameters.update({"event_value": level})
    if not asked.strip():
        result.add_warning("survival_event_value", f"Событием считается «{level}», цензурой — «{other}»", Severity.INFO,
                           params={"event": level, "other": other})
    return level


def guess_event_level(levels: list[str], column: str) -> str | None:
    """1 из {0, 1}; 2 из {1, 2} (как в R); «да», «погибло»…; колонка «censored» читается наоборот."""
    numbers = {lev: n for lev, n in zip(levels, _to_float(levels)) if np.isfinite(n)}
    if len(numbers) == len(levels):
        values = set(numbers.values())
        codes = next((pair for pair in ((0.0, 1.0), (1.0, 2.0)) if values <= set(pair)), None)
        if codes is None:
            return None
        pick = codes[0] if column_names.is_censoring(column) else codes[1]
        return next((lev for lev, n in numbers.items() if n == pick), f"{pick:g}")  # нет в данных — событий нет
    yes = [lev for lev in levels if lev.lower() in _EVENT_WORDS]
    no = [lev for lev in levels if lev.lower() in _NO_EVENT_WORDS]
    if column_names.is_censoring(column):  # «цензура: да/нет» — событие там, где «нет»
        yes, no = no, yes
    if len(yes) == 1:
        return yes[0]
    rest = [lev for lev in levels if lev not in no]
    return rest[0] if len(no) == 1 and len(rest) == 1 else None


def _moments(text: str) -> list[float]:
    """Моменты времени: числа через «;» или пробел, запятая — десятичная."""
    values = sorted(set(parse_numbers(text)))
    if any(v < 0 for v in values):
        raise ValueError("Моменты времени не могут быть отрицательными")
    return values


# --- Кривая одной группы ------------------------------------------------------------


def km_curve(frame: pd.DataFrame, alpha: float) -> dict[str, np.ndarray]:
    """S(t) в каждый момент с событием или цензурой: риск, события, цензура, SE и ДИ."""
    t, inverse = np.unique(frame["time"].to_numpy(float), return_inverse=True)
    d = np.bincount(inverse, weights=frame["event"], minlength=len(t))
    c = np.bincount(inverse, minlength=len(t)) - d
    n = len(frame) - np.concatenate([[0], np.cumsum(d + c)[:-1]])
    surv = np.cumprod(1 - d / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        hazard = np.where(n > d, d / (n * (n - d)), np.inf)  # слагаемые Гринвуда
        green = np.cumsum(hazard)
        width = stats.norm.ppf(1 - alpha / 2) * np.sqrt(green) / np.abs(np.log(surv))
        lower, upper = surv ** np.exp(width), surv ** np.exp(-width)
    dead, whole = surv <= 0, surv >= 1
    lower, upper = np.where(whole, 1.0, lower), np.where(whole, 1.0, upper)
    lower, upper = np.where(dead, np.nan, lower), np.where(dead, np.nan, upper)
    se = np.where(dead, 0.0, surv * np.sqrt(np.where(dead, 0.0, green)))
    return {"t": t, "n": n, "d": d, "c": c, "s": surv, "se": se, "lower": lower, "upper": upper,
            "hazard": np.where(n > d, hazard, 0.0)}


def crossing(t: np.ndarray, y: np.ndarray, level: float = 0.5, tol: float = 1.5e-8) -> float | None:
    """Первое t, где ступенька не выше level; ровно level — середина плато (как в survfit)."""
    ok = np.isfinite(y) & (y < level + tol)
    if not ok.any():
        return None
    ts, ys = t[ok], y[ok]
    if abs(ys[0] - level) < tol and (ys < ys[0] - tol).any():
        return float((ts[0] + ts[np.argmax(ys < ys[0] - tol)]) / 2)
    return float(ts[0])


def restricted_mean(curve: dict, tau: float) -> tuple[float, float]:
    """Площадь под S(t) до τ и её SE (Гринвуд)."""
    inside = curve["t"] < tau
    edges = np.concatenate([[0.0], curve["t"][inside], [tau]])
    area = np.diff(edges) * np.concatenate([[1.0], curve["s"][inside]])
    tail = area.sum() - np.cumsum(area)[:-1]  # площадь правее каждого момента
    return float(area.sum()), float(np.sqrt(np.sum(tail ** 2 * curve["hazard"][inside])))


def _summary(g: str, curve: dict, tau: float, alpha: float) -> dict:
    mean, se = restricted_mean(curve, tau)
    z = stats.norm.ppf(1 - alpha / 2)
    return {"group": g, "n": int(curve["n"][0]), "events": int(curve["d"].sum()), "censored": int(curve["c"].sum()),
            "median": crossing(curve["t"], curve["s"]), "median_lower": crossing(curve["t"], curve["lower"]),
            "median_upper": crossing(curve["t"], curve["upper"]), "rmst": mean, "rmst_se": se,
            "rmst_lower": mean - z * se, "rmst_upper": mean + z * se}


def _finite(v: float) -> float | None:
    return float(v) if np.isfinite(v) else None


def _rows(g: str, curve: dict, named: bool) -> list[dict]:
    """Таблица кривой — для графика и выгрузки."""
    return [({"group": g} if named else {}) | {
        "time": float(curve["t"][i]), "at_risk": int(curve["n"][i]), "events": int(curve["d"][i]),
        "censored": int(curve["c"][i]), "survival": float(curve["s"][i]), "se": float(curve["se"][i]),
        "ci_lower": _finite(curve["lower"][i]), "ci_upper": _finite(curve["upper"][i])} for i in range(len(curve["t"]))]


def _at(g: str, curve: dict, t: float) -> dict:
    """S(t) в заданный момент; позже последнего наблюдения оценки нет (кроме S = 0)."""
    i = int(np.searchsorted(curve["t"], t, side="right")) - 1
    risk = int(curve["n"][0] - np.sum((curve["d"] + curve["c"])[curve["t"] < t]))
    row = {"group": g, "time": t, "at_risk": risk}
    if i < 0:
        return row | {"survival": 1.0, "ci_lower": 1.0, "ci_upper": 1.0}
    if t > curve["t"][-1] and curve["s"][-1] > 0:
        return row | {"survival": None, "ci_lower": None, "ci_upper": None}
    return row | {"survival": float(curve["s"][i]), "ci_lower": _finite(curve["lower"][i]),
                  "ci_upper": _finite(curve["upper"][i])}


# --- Сравнение кривых ----------------------------------------------------------------


def g_rho_test(frame: pd.DataFrame, levels: list[str], rho: float) -> dict:
    """O, E и χ² семейства G-rho; колонка block — страты (суммы по стратам)."""
    k = len(levels)
    observed, expected, var = np.zeros(k), np.zeros(k), np.zeros((k, k))
    code = frame["group"].map({g: i for i, g in enumerate(levels)}).to_numpy()
    strata = frame["block"].to_numpy() if "block" in frame else np.zeros(len(frame))
    for stratum in dict.fromkeys(strata):
        part = strata == stratum
        o, e, v = _stratum_sums(frame["time"].to_numpy(float)[part], frame["event"].to_numpy()[part], code[part], k, rho)
        observed, expected, var = observed + o, expected + e, var + v
    used = expected > 0
    df = int(used.sum()) - 1
    diff = (observed - expected)[used]
    v = var[np.ix_(used, used)]
    if np.trace(v) < 1e-12:  # все события в один момент у всех: порядка гибели нет, сравнивать нечего
        df = 0
    chi2 = float(diff @ np.linalg.pinv(v) @ diff) if df > 0 else float("nan")
    return {"observed": observed, "expected": expected, "var": var, "chi2": chi2, "df": df,
            "p": float(stats.chi2.sf(chi2, df)) if df > 0 else float("nan")}


def _stratum_sums(time: np.ndarray, event: np.ndarray, code: np.ndarray, k: int, rho: float):
    """Σ w·d_g, Σ w·d·n_g/n и гипергеометрическая ковариация по моментам событий одной страты."""
    moments = np.unique(time[event == 1])
    member = code[None, :] == np.arange(k)[:, None]
    observed, expected, var, surv = np.zeros(k), np.zeros(k), np.zeros((k, k)), 1.0
    for t in moments:
        risk = (member & (time >= t)).sum(axis=1).astype(float)
        died = (member & (time == t) & (event == 1)).sum(axis=1).astype(float)
        n, d, w = risk.sum(), died.sum(), surv ** rho
        share = risk / n
        observed += w * died
        expected += w * d * share
        if n > 1:
            var += w ** 2 * d * (n - d) / (n - 1) * (np.diag(share) - np.outer(share, share))
        surv *= 1 - d / n
    return observed, expected, var


def _compare(frame: pd.DataFrame, levels: list[str], rho: float, correction: str, result: StatResult) -> None:
    """Общий тест кривых, O и E по группам, пары при трёх и более группах."""
    test = g_rho_test(frame, levels, rho)
    result.p_value = _finite(test["p"])
    if result.p_value is None:
        result.add_warning("survival_no_comparison", "Сравнить кривые нельзя: ни в один момент с событием в группе риска "
                           "нет объектов разных групп с разным исходом", Severity.WARNING)
        return
    result.statistics.update({"chi2": test["chi2"], "df": test["df"]})
    result.parameters["observed_expected"] = [
        {"group": g, "observed": float(o), "expected": float(e), "ratio": float(o / e) if e > 0 else None}
        for g, o, e in zip(levels, test["observed"], test["expected"])]
    if "block" in frame:
        result.parameters["n_strata"] = int(frame["block"].nunique())
    low = [g for g, e in zip(levels, test["expected"]) if e < _MIN_EXPECTED]
    if low:
        result.add_warning("survival_few_expected", f"Ожидаемых событий меньше {_MIN_EXPECTED}: {', '.join(low)}. P по χ² "
                           "приближённый", Severity.INFO, params={"groups": ", ".join(low), "min": _MIN_EXPECTED})
    if len(levels) > 2:
        result.parameters.update({"pairwise": _pairs(frame, levels, rho, correction), "correction": correction})


def _pairs(frame: pd.DataFrame, levels: list[str], rho: float, correction: str) -> list[dict]:
    """Тест каждой пары групп на её строках с поправкой на число пар."""
    rows = []
    for a, b in combinations(levels, 2):
        test = g_rho_test(frame[frame["group"].isin([a, b])], [a, b], rho)
        rows.append({"group1": a, "group2": b, "chi2": _finite(test["chi2"]), "p": _finite(test["p"])})
    known = [r for r in rows if r["p"] is not None]
    adjusted = multipletests([r["p"] for r in known], method=CORRECTIONS[correction])[1] if known else []
    for r, p in zip(known, adjusted):
        r["p_adjusted"] = float(p)
    return rows
