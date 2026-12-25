"""Регрессия Кокса: риск события в зависимости от группы и числовых переменных (решение 22.12.2026).

h(t | x) = h₀(t)·exp(x·β); exp(β) — отношение рисков (HR). Базовый риск h₀ не задаётся
[предл.: Cox 1972]. Оценка — максимум частного правдоподобия, совпавшие времена — по Эфрону
[предл.: Efron 1977], как ``survival::coxph`` в R.

- блоки (block) — страты: у каждой свой h₀;
- чашка, клетка, делянка (unit) — кластер: SE «сэндвич» по суммам остатков счёта кластера
  [предл.: Lin & Wei 1989]; правдоподобие зависимость не учитывает, поэтому общий тест — Вальда;
- пропорциональность рисков — тест счёта на β(t) = β + θ·g(t), g = 1 − S(t−) Каплана–Мейера
  [предл.: Grambsch & Therneau 1994], как ``cox.zph``;
- индекс согласия C — доля сравнимых пар, где событие раньше у объекта с большим риском
  [предл.: Harrell et al. 1982].
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

from core.report.schema import Severity, StatResult
from core.stats.levels import natural_key
from core.stats.multiple_regression import dependent_groups
from core.stats.pca import constant_columns
from core.stats.survival import CORRECTIONS, km_curve, survival_frame
from core.validation import column_names

_EVENTS_PER_TERM = 10  # событий на коэффициент меньше — оценки неустойчивы [предл.: Peduzzi et al. 1995]
_MIN_CLUSTERS = 20  # кластеров меньше — робастные SE занижены [BioStat]
_INFINITE_SE = 10.0  # SE коэффициента при x в долях SD больше — правдоподобие без максимума [BioStat]


@dataclass
class Design:
    """Данные модели: матрица x (в долях SD), время, событие, страты и кластеры."""

    x: np.ndarray
    time: np.ndarray
    event: np.ndarray
    strata: np.ndarray
    scale: np.ndarray
    names: list[str]
    terms: list[tuple[str, list[int]]]  # (член модели, номера его колонок)


def cox_regression(table: Any, value: str, event: str, group: str | None = None, block: str | None = None,
                   unit: str | None = None, covariates: str = "", reference: str = "", event_value: str = "",
                   correction: str = "holm", alpha: float = 0.05) -> StatResult:
    """value — время, event — событие, group — фактор, covariates — числовые колонки, block — страты, unit — кластер."""
    from core.stats.batch import _responses

    if correction not in CORRECTIONS:
        raise ValueError(f"correction ∈ {tuple(CORRECTIONS)}")
    result = StatResult(method="cox_regression")
    names = _responses(table, covariates, {value, event, group, block, unit}) if covariates.strip() else []
    if not names and not group:
        return _refuse(result, "cox_no_terms", "Выберите колонку групп или хотя бы одну числовую переменную")
    frame = _frame(table, value, event, {"group": group, "block": block, "unit": unit}, names, event_value, result)
    if frame is None:
        return result
    levels = _levels(frame, group, reference, result)
    if group and len(levels) < 2:
        return _refuse(result, "cox_one_group", "В колонке групп одна группа: сравнивать нечего")
    design = _design(frame, group, levels, names, result)
    if design is None:
        return result
    if unit and group:
        _shared_units(frame, result)
    result.parameters.update({"alpha": alpha, "time_name": value, "group_name": group, "variables": names,
                              **({"n_strata": len(set(design.strata))} if block else {})})
    _fill(result, design, frame["unit"].to_numpy() if unit else None, levels, correction, alpha)
    return result


def _refuse(result: StatResult, code: str, text: str, **params) -> StatResult:
    result.add_warning(code, text, Severity.ERROR, params=params)
    return result


# --- Данные ---------------------------------------------------------------------------


def _frame(table: Any, value: str, event: str, slots: dict[str, str | None], names: list[str], event_value: str,
           result: StatResult):
    """Полные строки: время, событие 1/0, факторы и числовые переменные (x0, x1, …)."""
    from core.validation.parser import is_missing

    def labels(col: str) -> list[str]:
        return ["" if is_missing(v) else str(v).strip() for v in table.column_values(col)]

    factors: dict[str, list | None] = {k: labels(c) if c else None for k, c in slots.items()}
    for i, x in enumerate(table.aligned_numeric(names) if names else []):
        factors[f"x{i}"] = ["" if v != v else repr(float(v)) for v in x]
    frame = survival_frame(table.column_values(value), labels(event), factors, event_value, {"event": event}, result)
    if frame is not None:
        for i in range(len(names)):
            frame[f"x{i}"] = frame[f"x{i}"].astype(float)
    return frame


def _shared_units(frame, result: StatResult) -> None:
    """Одна метка кластера в разных группах — часто это разные чашки с номерами «1, 2, 3» в каждой группе."""
    shared = int((frame.groupby("unit")["group"].nunique() > 1).sum())
    if shared:
        result.add_warning("cox_shared_units", f"Метки кластеров встречаются в нескольких группах: {shared}. Они считаются "
                           "одними и теми же кластерами", Severity.WARNING, params={"n": shared})


def _levels(frame, group: str | None, reference: str, result: StatResult) -> list[str]:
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


def _design(frame, group: str | None, levels: list[str], names: list[str], result: StatResult) -> Design | None:
    """Фиктивные колонки групп против опорной и числовые переменные; отказ при постоянных и зависимых."""
    columns = [(f"{lv} / {levels[0]}", (frame["group"] == lv).to_numpy(float)) for lv in levels[1:]]
    columns += [(nm, frame[f"x{i}"].to_numpy(float)) for i, nm in enumerate(names)]
    labels, x = [c[0] for c in columns], np.column_stack([c[1] for c in columns])
    k = len(levels) - 1 if group else 0
    terms = ([(group, list(range(k)))] if group else []) + [(nm, [k + i]) for i, nm in enumerate(names)]
    flat = constant_columns(x, x.std(axis=0))
    if flat.any():
        const = ", ".join(nm for nm, f in zip(labels, flat) if f)
        _refuse(result, "cox_constant", f"Постоянные колонки: {const}", columns=const)
        return None
    if groups := dependent_groups(np.column_stack([np.ones(len(x)), x]), labels):
        text = "; ".join(", ".join(g) for g in groups)
        _refuse(result, "perfect_collinearity", f"Переменные линейно зависимы: {text}. Удали "
                "по одной переменной из каждой группы.", groups=text)
        return None
    strata = frame["block"].to_numpy() if "block" in frame else np.full(len(frame), "")
    scale = x.std(axis=0)
    return Design((x - x.mean(axis=0)) / scale, frame["time"].to_numpy(float), frame["event"].to_numpy(int), strata,
                  scale, labels, terms)


# --- Частное правдоподобие ----------------------------------------------------------------


@dataclass
class Slots:
    """По строке на событие: l-я из d смертей момента вычитает долю l/d их же вклада (Эфрон)."""

    time: np.ndarray
    stratum: np.ndarray
    share: np.ndarray  # l/d
    total: np.ndarray  # Σ exp(η) под риском с поправкой
    mean: np.ndarray
    cov: np.ndarray


def _slots(d: Design, columns: list[int], beta: np.ndarray) -> Slots:
    parts = [_stratum_slots(d, columns, beta, s) for s in dict.fromkeys(d.strata) if d.event[d.strata == s].any()]
    return Slots(*(np.concatenate(a) for a in zip(*parts)))


def _stratum_slots(d: Design, columns: list[int], beta: np.ndarray, stratum: Any) -> tuple:
    keep = d.strata == stratum
    x, time, dead = d.x[keep][:, columns], d.time[keep], d.event[keep] == 1
    risk = np.exp(np.clip(x @ beta, -700, 700))
    moments, count = np.unique(time[dead], return_counts=True)
    at = np.searchsorted(moments, time, side="right") - 1  # последний момент события, где объект ещё под риском
    first = x * risk[:, None]
    second = first[:, :, None] * x[:, None, :]
    sums = [_from_end(v, at, len(moments)) for v in (risk, first, second)]
    ties = [_by_moment(v[dead], at[dead], len(moments)) for v in (risk, first, second)]
    k = np.repeat(np.arange(len(moments)), count)
    share = (np.arange(len(k)) - np.repeat(np.cumsum(count) - count, count)) / count[k]
    total = sums[0][k] - share * ties[0][k]
    mean = (sums[1][k] - share[:, None] * ties[1][k]) / total[:, None]
    cov = (sums[2][k] - share[:, None, None] * ties[2][k]) / total[:, None, None] - mean[:, :, None] * mean[:, None, :]
    return moments[k], np.full(len(k), stratum, dtype=object), share, total, mean, cov


def _by_moment(v: np.ndarray, at: np.ndarray, m: int) -> np.ndarray:
    out = np.zeros((m, *v.shape[1:]))
    np.add.at(out, at[at >= 0], v[at >= 0])
    return out


def _from_end(v: np.ndarray, at: np.ndarray, m: int) -> np.ndarray:
    """Суммы по множеству риска каждого момента: все, кто выбыл не раньше него."""
    return np.cumsum(_by_moment(v, at, m)[::-1], axis=0)[::-1]


def fit_model(d: Design, columns: list[int]) -> dict:
    """Ньютон–Рафсон с делением шага пополам; loglik — логарифм частного правдоподобия."""
    x_dead = d.x[d.event == 1][:, columns]
    beta = np.zeros(len(columns))

    def state(b: np.ndarray) -> tuple[Slots, float]:
        s = _slots(d, columns, b)
        return s, float((x_dead @ b).sum() - np.log(s.total).sum())

    slots, loglik = state(beta)
    null, score_stat, converged = loglik, 0.0, not columns
    for step_no in range(50 if columns else 0):
        score, info = x_dead.sum(axis=0) - slots.mean.sum(axis=0), slots.cov.sum(axis=0)
        step = np.linalg.pinv(info, hermitian=True) @ score
        if step_no == 0:
            score_stat = float(score @ step)
        if abs(score @ step) < 1e-12:
            converged = True
            break
        for _ in range(30):
            trial, value = state(beta + step)
            if np.isfinite(value) and value >= loglik - 1e-10 * abs(loglik):
                break
            step = step / 2
        beta, slots, loglik = beta + step, trial, value
    info = slots.cov.sum(axis=0) if columns else np.zeros((0, 0))
    return {"beta": beta, "loglik": loglik, "null": null, "score": score_stat, "info": info, "slots": slots,
            "converged": converged}


def score_residuals(d: Design, fit: dict) -> np.ndarray:
    """Вклад каждого объекта в производную правдоподобия (со связками по Эфрону); сумма — ноль."""
    s, out = fit["slots"], np.zeros_like(d.x)
    for stratum in dict.fromkeys(s.stratum):
        rows, own = np.flatnonzero(d.strata == stratum), s.stratum == stratum
        x, time, risk = d.x[rows], d.time[rows], np.exp(d.x[rows] @ fit["beta"])
        t, mean, hazard, share = s.time[own], s.mean[own], 1 / s.total[own], s.share[own]
        upto = np.searchsorted(t, time, side="right")
        sum_h = np.concatenate([[0.0], np.cumsum(hazard)])[upto]
        sum_m = np.vstack([np.zeros(x.shape[1]), np.cumsum(mean * hazard[:, None], axis=0)])[upto]
        part = -risk[:, None] * (x * sum_h[:, None] - sum_m)
        for i in np.flatnonzero(d.event[rows] == 1):
            tie = t == time[i]
            gap = x[i] - mean[tie]
            part[i] += gap.mean(axis=0) + risk[i] * ((share[tie] * hazard[tie])[:, None] * gap).sum(axis=0)
        out[rows] = part
    return out


def _covariance(d: Design, fit: dict, unit: np.ndarray | None) -> np.ndarray:
    """Обратная информация; с кластерами — «сэндвич» по суммам остатков счёта."""
    inverse = np.linalg.pinv(fit["info"], hermitian=True)
    if unit is None:
        return inverse
    _, code = np.unique(unit.astype(str), return_inverse=True)
    sums = _by_moment(score_residuals(d, fit), code, code.max() + 1) @ inverse
    return sums.T @ sums


def concordance(d: Design, eta: np.ndarray) -> float | None:
    """C Харрелла внутри страт: цензура в момент события считается более поздней, равные η — половина."""
    good = pairs = 0.0
    for i in np.flatnonzero(d.event == 1):
        later = (d.strata == d.strata[i]) & ((d.time > d.time[i]) | ((d.time == d.time[i]) & (d.event == 0)))
        gap = eta[i] - eta[later]
        good += np.sum(gap > 1e-12) + 0.5 * np.sum(np.abs(gap) <= 1e-12)
        pairs += len(gap)
    return float(good / pairs) if pairs else None


def proportional_hazards(d: Design, fit: dict) -> list[dict]:
    """Тест счёта для x·g(t), g — 1 − S(t−) по всем строкам: по членам модели и общий (как cox.zph)."""
    import pandas as pd

    s, p = fit["slots"], d.x.shape[1]
    curve = km_curve(pd.DataFrame({"time": d.time, "event": d.event}), 0.05)
    left = np.concatenate([[1.0], curve["s"]])
    g = 1 - left[np.searchsorted(curve["t"], s.time, side="left")]
    dead = d.event == 1
    g_dead = 1 - left[np.searchsorted(curve["t"], d.time[dead], side="left")]
    center = g.mean()
    g, g_dead = g - center, g_dead - center
    score = (d.x[dead] * g_dead[:, None]).sum(axis=0) - (s.mean * g[:, None]).sum(axis=0)
    cross, square = (np.tensordot(w, s.cov, axes=1) for w in (g, g ** 2))
    schur = square - cross @ np.linalg.pinv(fit["info"], hermitian=True) @ cross
    out = []
    for name, cols in [*d.terms, *([("", list(range(p)))] if len(d.terms) > 1 else [])]:
        # Для одного члена остальные θ равны нулю, их строк в информации нет.
        part = schur[np.ix_(cols, cols)]
        chi2 = float(score[cols] @ np.linalg.pinv(part, hermitian=True) @ score[cols])
        out.append({"term": name, "chi2": chi2, "df": len(cols), "p": float(stats.chi2.sf(chi2, len(cols)))})
    return out


# --- Результат ------------------------------------------------------------------------------


def _fill(result: StatResult, d: Design, unit: np.ndarray | None, levels: list[str], correction: str, alpha: float) -> None:
    fit = fit_model(d, list(range(d.x.shape[1])))
    cov = _covariance(d, fit, unit)
    infinite = np.sqrt(np.diag(np.linalg.pinv(fit["info"], hermitian=True))) > _INFINITE_SE
    infinite |= np.diag(fit["info"]) < 1e-6
    beta, var = fit["beta"] / d.scale, cov / np.outer(d.scale, d.scale)
    result.parameters["hazard_ratios"] = [_ratio(nm, beta[j], var[j, j], alpha, bool(infinite[j]))
                                          for j, nm in enumerate(d.names)]
    result.parameters["term_tests"] = [_term_test(d, fit, cov, name, cols, unit is not None) for name, cols in d.terms]
    _overall(result, d, fit, cov, unit)
    if unit is not None and infinite.any():
        _drop_wald(result, d, infinite)
    if len(levels) > 2:
        result.parameters.update({"pairwise": _pairs(levels, beta, var, infinite, correction, alpha),
                                  "correction": correction})
    if not infinite.any():
        result.parameters["proportional_hazards"] = proportional_hazards(d, fit)
        result.parameters["schoenfeld"] = _schoenfeld(d, fit)
    _notes(result, d, infinite, unit, alpha)


def _ratio(name: str, b: float, var: float, alpha: float, infinite: bool) -> dict:
    """HR с ДИ Вальда; у бесконечной оценки чисел нет, только направление."""
    if infinite:
        return {"term": name, "coef": None, "se": None, "hr": None, "ci_lower": None, "ci_upper": None, "z": None,
                "p": None, "direction": "up" if b > 0 else "down"}
    se = float(np.sqrt(var))
    half = stats.norm.ppf(1 - alpha / 2) * se
    z = float(b / se) if se > 0 else float("nan")
    return {"term": name, "coef": float(b), "se": se, "hr": float(np.exp(b)), "ci_lower": float(np.exp(b - half)),
            "ci_upper": float(np.exp(b + half)), "z": z, "p": float(2 * stats.norm.sf(abs(z)))}


def _wald(beta: np.ndarray, cov: np.ndarray) -> float:
    return float(beta @ np.linalg.pinv(cov, hermitian=True) @ beta)


def _term_test(d: Design, fit: dict, cov: np.ndarray, name: str, cols: list[int], robust: bool) -> dict:
    """Вклад члена: отношение правдоподобия с моделью без него; с кластерами — робастный Вальд."""
    if robust:
        chi2 = _wald(fit["beta"][cols], cov[np.ix_(cols, cols)])
    else:
        chi2 = max(2 * (fit["loglik"] - fit_model(d, [j for j in range(d.x.shape[1]) if j not in cols])["loglik"]), 0.0)
    return {"term": name, "chi2": chi2, "df": len(cols), "p": float(stats.chi2.sf(chi2, len(cols)))}


def _drop_wald(result: StatResult, d: Design, infinite: np.ndarray) -> None:
    """У бесконечной оценки χ² Вальда зависит от шага, на котором остановились итерации (χ² = 2540): не показываем."""
    for row, (_, cols) in zip(result.parameters["term_tests"], d.terms):
        if infinite[cols].any():
            row.update({"chi2": None, "p": None})
    result.p_value = result.statistics["chi2"] = None


def _overall(result: StatResult, d: Design, fit: dict, cov: np.ndarray, unit: np.ndarray | None) -> None:
    """Общий тест: отношение правдоподобия, с кластерами — Вальда; рядом — логарифм правдоподобия и C."""
    p = d.x.shape[1]
    chi2 = _wald(fit["beta"], cov) if unit is not None else 2 * (fit["loglik"] - fit["null"])
    result.p_value = float(stats.chi2.sf(chi2, p))
    result.statistics.update({"chi2": chi2, "df": p, "concordance": concordance(d, d.x @ fit["beta"]),
                              "loglik": fit["loglik"], "aic": 2 * p - 2 * fit["loglik"]})
    result.parameters["overall_test"] = "wald" if unit is not None else "lr"
    if unit is not None:
        result.parameters["n_clusters"] = len(set(unit))


def _pairs(levels: list[str], beta: np.ndarray, var: np.ndarray, infinite: np.ndarray, correction: str,
           alpha: float) -> list[dict]:
    """HR всех пар групп (group2 / group1); P с поправкой, ДИ — без неё."""
    k = len(levels) - 1
    b, v, bad = np.zeros(k + 1), np.zeros((k + 1, k + 1)), np.concatenate([[False], infinite[:k]])
    b[1:], v[1:, 1:] = beta[:k], var[:k, :k]
    rows = []
    for i, j in combinations(range(k + 1), 2):
        row = _ratio("", b[j] - b[i], v[i, i] + v[j, j] - 2 * v[i, j], alpha, bool(bad[i] or bad[j]))
        rows.append({"group1": levels[i], "group2": levels[j],
                     **{key: row[key] for key in ("hr", "ci_lower", "ci_upper", "p")}})
    known = [r for r in rows if r["p"] is not None]
    adjusted = multipletests([r["p"] for r in known], method=CORRECTIONS[correction])[1] if known else []
    for r, p in zip(known, adjusted):
        r["p_adjusted"] = float(p)
    return rows


def _schoenfeld(d: Design, fit: dict) -> list[dict]:
    """Масштабированные остатки Шёнфельда + β: при пропорциональных рисках — вокруг горизонтали β."""
    s, dead = fit["slots"], np.flatnonzero(d.event == 1)
    gap = np.array([d.x[i] - s.mean[(s.time == d.time[i]) & (s.stratum == d.strata[i])].mean(axis=0) for i in dead])
    scaled = (len(dead) * gap @ np.linalg.pinv(fit["info"], hermitian=True) + fit["beta"]) / d.scale
    return [{"term": nm, "time": d.time[dead].tolist(), "value": scaled[:, j].tolist(),
             "coef": float(fit["beta"][j] / d.scale[j])} for j, nm in enumerate(d.names)]


def _notes(result: StatResult, d: Design, infinite: np.ndarray, unit: np.ndarray | None, alpha: float) -> None:
    events, p = int(d.event.sum()), d.x.shape[1]
    if infinite.any():
        listed = ", ".join(nm for nm, bad in zip(d.names, infinite) if bad)
        result.add_warning("cox_infinite", f"Оценка уходит в бесконечность: {listed}. В одной из групп нет событий или "
                           "переменная полностью упорядочивает их", Severity.WARNING, params={"terms": listed})
    if events < _EVENTS_PER_TERM * p:
        result.add_warning("cox_few_events", f"Событий {events} на {p} коэффициентов: меньше {_EVENTS_PER_TERM} на каждый, "
                           "оценки неустойчивы", Severity.WARNING, params={"events": events, "p": p, "min": _EVENTS_PER_TERM})
    broken = [r for r in result.parameters.get("proportional_hazards", []) if r["term"] and r["p"] < alpha]
    if broken:
        listed = ", ".join(r["term"] for r in broken)
        result.add_warning("cox_nonproportional", f"Отношение рисков меняется со временем: {listed}", Severity.WARNING,
                           params={"terms": listed})
    if unit is not None and (g := len(set(unit))) < _MIN_CLUSTERS:
        result.add_warning("cox_few_clusters", f"Кластеров {g}: при числе меньше {_MIN_CLUSTERS} робастные SE занижены",
                           Severity.WARNING, params={"g": g, "min": _MIN_CLUSTERS})
