"""Регрессия для данных ниже предела обнаружения (Тобит; решение 22.12.2026, этап 5).

Полностью наблюдаемое значение даёт плотность φ, значение ниже предела L — вероятность Φ((L − μ)/σ)
[предл.: Tobin 1958; Amemiya 1984]. По умолчанию нормально распределён логарифм: концентрации положительны
и скошены, эффекты — отношения геометрических средних. Как ``survival::survreg(type = "left")`` в R.

В параметрах γ = β/σ, θ = 1/σ логарифм правдоподобия вогнут [предл.: Olsen 1978], поэтому максимум один
и Ньютон–Рафсон его находит. Ковариация (β, log σ) — обратная наблюдаемая информация.
Группа или блок без единого обнаруженного значения имеет оценку −∞ и нулевой вклад в правдоподобие:
такие строки исключаются из подгонки, а группа называется прямо.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from core.report.schema import Severity, StatResult
from core.stats.censored_data import note_counts, read_censored
from core.stats.levels import natural_key
from core.stats.multiple_regression import dependent_groups
from core.stats.survival import CORRECTIONS, km_curve
from core.validation.types import is_missing

DISTRIBUTIONS = ("lognormal", "normal")
_MAX_SHARE = 0.8  # ниже предела больше 80% группы — оценка почти целиком из модели [предл.: Helsel 2012]
_SMALL_DF = 20  # n − p меньше: z-тесты и σ без поправки заметно оптимистичны [BioStat]


def censored_regression(table: Any, value: str, below: str | None = None, group: str | None = None,
                        block: str | None = None, lod: str = "", below_value: str = "", covariates: str = "",
                        distribution: str = "lognormal", control: str = "", correction: str = "holm",
                        alpha: float = 0.05) -> StatResult:
    """value — отклик («<0.05» или числа), below — признак «ниже предела», block — блоки, covariates — числовые."""
    from core.stats.batch import _responses

    if distribution not in DISTRIBUTIONS or correction not in CORRECTIONS:
        raise ValueError(f"distribution ∈ {DISTRIBUTIONS}; correction ∈ {tuple(CORRECTIONS)}")
    result = StatResult(method="censored_regression")
    names = _responses(table, covariates, {value, below, group, block}) if covariates.strip() else []
    frame = _frame(table, value, below, {"group": group, "block": block}, names, lod, below_value, result)
    if frame is None or not _check(frame, group, names, distribution, result):
        return result
    if distribution == "lognormal":
        frame["y"] = np.log(frame["y"])
    levels = sorted(frame["group"].unique(), key=natural_key) if group else []
    if control.strip() and control.strip() not in levels:
        raise ValueError(f"Группы «{control}» нет в данных: {', '.join(levels[:10])}")
    result.parameters.update({"alpha": alpha, "distribution": distribution, "value_name": value, "group_name": group,
                              "variables": names, "control": control.strip()})
    _fill(result, frame, levels, names, control.strip(), correction, alpha)
    return result


def _refuse(result: StatResult, code: str, text: str, **params) -> None:
    result.add_warning(code, text, Severity.ERROR, params=params)


# --- Данные ---------------------------------------------------------------------------


def _frame(table: Any, value: str, below: str | None, factors: dict[str, str | None], names: list[str], lod: str,
           below_value: str, result: StatResult) -> pd.DataFrame | None:
    """Полные строки: y (число или предел), below, group, block, x0…"""
    data = read_censored(table, value, below, lod, below_value, result)
    if data is None:
        return None
    frame = pd.DataFrame({"y": data.value, "below": data.below})
    keep = np.isfinite(data.value)
    for key, column in factors.items():
        if column:
            frame[key] = ["" if is_missing(v) else str(v).strip() for v in table.column_values(column)]
            keep &= (frame[key] != "").to_numpy()
    for i, x in enumerate(table.aligned_numeric(names) if names else []):
        frame[f"x{i}"] = x
        keep &= np.isfinite(frame[f"x{i}"]).to_numpy()
    frame = frame[keep].reset_index(drop=True)
    note_counts(result, frame["y"].to_numpy(), frame["below"].to_numpy(), int((~keep).sum()))
    result.n = len(frame)
    named = "group" in frame
    result.parameters["values"] = [({"group": g} if named else {}) | {"value": float(v), "below_limit": bool(b)} for g, v, b in
                                   zip(frame["group"] if named else frame["y"], frame["y"], frame["below"])]
    return frame


def _check(frame: pd.DataFrame, group: str | None, names: list[str], distribution: str, result: StatResult) -> bool:
    seen = frame.loc[~frame["below"], "y"]
    if len(set(seen)) < 2:
        _refuse(result, "censored_too_few", "Обнаружено меньше двух разных значений: оценивать разброс не по чему")
        return False
    if distribution == "lognormal" and (frame["y"] <= 0).any():
        _refuse(result, "censored_nonpositive", "Есть значения ≤ 0, а логарифм берётся только от положительных: задайте "
                "предел обнаружения или выберите нормальное распределение")
        return False
    if group and frame["group"].nunique() < 2:
        _refuse(result, "censored_one_group", "В колонке групп одна группа: сравнивать нечего")
        return False
    flat = [nm for i, nm in enumerate(names) if frame[f"x{i}"].nunique() < 2]
    if flat:
        _refuse(result, "cox_constant", f"Постоянные колонки: {', '.join(flat)}", columns=", ".join(flat))
        return False
    return True


# --- Правдоподобие ----------------------------------------------------------------------


def _drop_undetected(frame: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    """Убрать уровни, где всё ниже предела: их вклад в максимум правдоподобия — ноль."""
    while True:
        gone = np.zeros(len(frame), bool)
        for f in factors:
            gone |= frame.groupby(f)["below"].transform("all").to_numpy()
        if not gone.any():
            return frame
        frame = frame[~gone].reset_index(drop=True)


def _design(frame: pd.DataFrame, factors: list[str], covariates: list[str]) -> tuple[np.ndarray, list[tuple[str, Any]]]:
    """Константа, фиктивные колонки (первый уровень опорный), числовые переменные как есть."""
    columns, keys = [np.ones(len(frame))], [("const", None)]
    for f in factors:
        for level in sorted(frame[f].unique(), key=natural_key)[1:]:
            columns.append((frame[f] == level).to_numpy(float))
            keys.append((f, level))
    for x in covariates:
        columns.append(frame[x].to_numpy(float))
        keys.append((x, None))
    return np.column_stack(columns), keys


def fit_tobit(y: np.ndarray, below: np.ndarray, x: np.ndarray) -> dict:
    """Максимум правдоподобия: β, σ, ковариация (β, log σ), log L; x — матрица полного ранга."""
    center, scale = x.mean(axis=0), x.std(axis=0)
    center[scale == 0], scale[scale == 0] = 0.0, 1.0
    shift, spread = y.mean(), y.std() or 1.0
    z = np.column_stack([-(x - center) / scale, (y - shift) / spread])
    p, seen = x.shape[1], int((~below).sum())
    start, *_ = np.linalg.lstsq(-z[:, :p], z[:, p], rcond=None)
    theta = 1 / max(float(np.std(z[:, p] + z[:, :p] @ start)), 0.05)
    par = np.append(start * theta, theta)
    value, grad, hess = _olsen(par, z, below, seen)
    converged = False
    for _ in range(200):
        step = np.linalg.solve(hess, -grad)
        if float(grad @ step) < 1e-16 * max(1.0, abs(value)):
            converged = True
            break
        size = 1.0
        while size > 1e-10:
            trial = par + size * step
            if trial[p] > 0 and (new := _olsen(trial, z, below, seen))[0] >= value - 1e-12 * abs(value):
                break
            size /= 2
        par, (value, grad, hess) = trial, new
    gamma, theta = par[:p], par[p]
    jac = np.zeros((p + 1, p + 1))  # (γ, θ) → (β, log σ) в стандартных единицах
    jac[:p, :p], jac[:p, p], jac[p, p] = np.eye(p) / theta, -gamma / theta ** 2, -1 / theta
    cov = jac @ np.linalg.inv(-hess) @ jac.T
    back = np.zeros((p + 1, p + 1))  # обратно к единицам данных: константа вбирает сдвиги
    back[:p, :p], back[p, p] = np.diag(spread / scale), 1.0
    back[0, :p] -= spread * center / scale * (np.arange(p) > 0)
    beta = back[:p, :p] @ (gamma / theta)
    beta[0] += shift
    return {"beta": beta, "sigma": spread / theta, "cov": back @ cov @ back.T, "converged": converged,
            "loglik": float(value - seen * np.log(spread))}


def _olsen(par: np.ndarray, z: np.ndarray, below: np.ndarray, seen: int) -> tuple[float, np.ndarray, np.ndarray]:
    """log L, градиент и гессиан по (γ, θ); z = (−x, y)."""
    eta = z @ par
    ratio = np.exp(stats.norm.logpdf(eta[below]) - stats.norm.logcdf(eta[below]))
    first, second = -eta, -np.ones_like(eta)
    first[below], second[below] = ratio, -ratio * (ratio + eta[below])
    value = seen * np.log(par[-1]) + stats.norm.logpdf(eta[~below]).sum() + stats.norm.logcdf(eta[below]).sum()
    grad, hess = z.T @ first, (z * second[:, None]).T @ z
    grad[-1] += seen / par[-1]
    hess[-1, -1] -= seen / par[-1] ** 2
    return float(value), grad, hess


def fit_frame(frame: pd.DataFrame, factors: list[str], covariates: list[str]) -> dict:
    """Подгонка модели; уровни без обнаруженных значений исключены (used — оставшиеся строки)."""
    used = _drop_undetected(frame, factors)
    x, keys = _design(used, factors, covariates)
    fit = fit_tobit(used["y"].to_numpy(float), used["below"].to_numpy(bool), x)
    return fit | {"keys": keys, "x": x, "used": used}


# --- Результат ------------------------------------------------------------------------------


def _fill(result: StatResult, frame: pd.DataFrame, levels: list[str], names: list[str], control: str, correction: str,
          alpha: float) -> None:
    factors = [f for f in ("group", "block") if f in frame]
    xs = [f"x{i}" for i in range(len(names))]
    used = _drop_undetected(frame, factors)
    if not _estimable(used, factors, xs, names, result):
        return
    fit = fit_frame(frame, factors, xs)
    logs = result.parameters["distribution"] == "lognormal"
    jacobian = float(frame.loc[~frame["below"], "y"].sum()) if logs else 0.0  # плотность y, а не log y
    p = fit["x"].shape[1]
    result.statistics.update({"sigma": fit["sigma"], "loglik": fit["loglik"] - jacobian,
                              "aic": 2 * (p + 1) - 2 * (fit["loglik"] - jacobian)})
    contrasts = _group_rows(fit, levels or [""], factors, xs)
    result.parameters["groups"] = [_group(g, frame, contrasts.get(g), fit, logs, alpha) for g in levels or [""]]
    if levels:
        result.parameters.update({"pairwise": _pairs(levels, contrasts, fit, control, logs, correction, alpha),
                                  "correction": correction})
    if xs:
        result.parameters["effects"] = [_effect(nm, _unit(fit, x), fit, logs, alpha) for nm, x in zip(names, xs)]
    _tests(result, frame, fit, factors, xs, names)
    if levels and factors == ["group"] and not xs:
        _equal_spread(result, frame, fit)
    result.parameters["residual_qq"] = _qq(fit)
    _notes(result, frame, levels, len(fit["used"]) - p)


def _estimable(used: pd.DataFrame, factors: list[str], xs: list[str], names: list[str], result: StatResult) -> bool:
    """Обнаруженных значений больше, чем коэффициентов, и колонки независимы."""
    x, keys = _design(used, factors, xs)
    labels = [names[int(f[1:])] if lv is None else str(lv) for f, lv in keys[1:]]
    if groups := dependent_groups(x, labels):
        text = "; ".join(", ".join(g) for g in groups)
        _refuse(result, "perfect_collinearity", f"Переменные линейно зависимы: {text}. Удали "
                "по одной переменной из каждой группы.", groups=text)
        return False
    seen = used[~used["below"]]
    y, xd = seen["y"].to_numpy(float), x[~used["below"].to_numpy(bool)]
    rest = y - xd @ np.linalg.lstsq(xd, y, rcond=None)[0]
    if len(seen) <= x.shape[1] or np.abs(rest).max() < 1e-10 * max(1.0, np.abs(y).max()):
        _refuse(result, "censored_too_many_terms", f"Обнаруженных значений {len(seen)}, коэффициентов {x.shape[1]}: модель "
                "слишком большая для этих данных", seen=len(seen), p=x.shape[1])
        return False
    return True


def _group_rows(fit: dict, levels: list[str], factors: list[str], xs: list[str]) -> dict[str, np.ndarray]:
    """Строки контрастов для средних групп: блоки с равными весами, числовые переменные на среднем."""
    base = np.zeros(len(fit["keys"]))
    blocks = fit["used"]["block"].nunique() if "block" in factors else 1
    for j, (f, _) in enumerate(fit["keys"]):
        base[j] = 1.0 if f == "const" else 1 / blocks if f == "block" else fit["used"][f].mean() if f in xs else 0.0
    if "group" not in factors:
        return {levels[0]: base}
    out = {}
    for g in set(fit["used"]["group"]):
        out[g] = base + np.array([float((f, lv) == ("group", g)) for f, lv in fit["keys"]])
    return out


def _unit(fit: dict, name: str) -> np.ndarray:
    return np.array([float(f == name) for f, _ in fit["keys"]])


def _estimate(row: np.ndarray, fit: dict, logs: bool, alpha: float) -> dict:
    """Оценка L·β с ДИ; на логарифмической шкале — экспонента (среднее геометрическое или отношение)."""
    value, p = float(row @ fit["beta"]), len(row)
    se = float(np.sqrt(row @ fit["cov"][:p, :p] @ row))
    half = stats.norm.ppf(1 - alpha / 2) * se
    back = np.exp if logs else float
    return {"estimate": float(back(value)), "ci_lower": float(back(value - half)), "ci_upper": float(back(value + half)),
            "se": se, "p": float(2 * stats.norm.sf(abs(value) / se))}


def _group(g: str, frame: pd.DataFrame, row: np.ndarray | None, fit: dict, logs: bool, alpha: float) -> dict:
    part = frame if g == "" and "group" not in frame else frame[frame["group"] == g]
    k = int(part["below"].sum())
    out = {"group": g, "n": len(part), "below": k, "share": k / len(part), "estimate": None, "ci_lower": None, "ci_upper": None}
    if row is not None:
        est = _estimate(row, fit, logs, alpha)
        out |= {key: est[key] for key in ("estimate", "ci_lower", "ci_upper")}
    return out


def _effect(name: str, row: np.ndarray, fit: dict, logs: bool, alpha: float) -> dict:
    return {"term": name} | _estimate(row, fit, logs, alpha)


def _pairs(levels: list[str], contrasts: dict, fit: dict, control: str, logs: bool, correction: str, alpha: float) -> list[dict]:
    """group2 / group1 (или разность); с контролем — только сравнения с ним. ДИ без поправки."""
    pairs = [(control, g) for g in levels if g != control] if control else list(combinations(levels, 2))
    rows = []
    for a, b in pairs:
        row = {"group1": a, "group2": b}
        if a in contrasts and b in contrasts:
            row |= _estimate(contrasts[b] - contrasts[a], fit, logs, alpha)
        else:
            row |= dict.fromkeys(("estimate", "ci_lower", "ci_upper", "se", "p"))
            if a in contrasts or b in contrasts:
                row["direction"] = "up" if b in contrasts else "down"
        rows.append(row)
    known = [r for r in rows if r["p"] is not None]
    adjusted = multipletests([r["p"] for r in known], method=CORRECTIONS[correction])[1] if known else []
    for r, p in zip(known, adjusted):
        r["p_adjusted"] = float(p)
    return rows


def _lr(full: float, frame: pd.DataFrame, factors: list[str], xs: list[str], df: int) -> dict:
    chi2 = max(2 * (full - fit_frame(frame, factors, xs)["loglik"]), 0.0)
    return {"chi2": chi2, "df": df, "p": float(stats.chi2.sf(chi2, df))}


def _tests(result: StatResult, frame: pd.DataFrame, fit: dict, factors: list[str], xs: list[str], names: list[str]) -> None:
    """Отношение правдоподобия: каждый член и всё вместе против модели из одних блоков."""
    labels = dict(zip(xs, names)) | {"group": result.parameters["group_name"], "block": "block"}
    size = {f: frame[f].nunique() - 1 for f in factors} | dict.fromkeys(xs, 1)
    terms = [t for t in (*factors, *xs) if size[t]]
    tests = [{"term": labels[t]} | _lr(fit["loglik"], frame, [f for f in factors if f != t], [x for x in xs if x != t], size[t])
             for t in terms]
    if len(tests) > 1:
        result.parameters["term_tests"] = [r for r, t in zip(tests, terms) if t != "block"]
    main = [t for t in terms if t != "block"]
    if main:
        whole = _lr(fit["loglik"], frame, [f for f in factors if f == "block"], [], sum(size[t] for t in main))
        result.p_value = whole["p"]
        result.statistics.update({"chi2": whole["chi2"], "df": whole["df"]})


def _equal_spread(result: StatResult, frame: pd.DataFrame, fit: dict) -> None:
    """Общая σ против своей у каждой группы (отношение правдоподобия), как survreg со strata(group)."""
    parts = [g for _, g in fit["used"].groupby("group")]
    if len(parts) < 2 or any(g.loc[~g["below"], "y"].nunique() < 2 for g in parts):
        return
    fits = [fit_frame(g, [], []) for g in parts]
    chi2 = max(2 * (sum(f["loglik"] for f in fits) - fit["loglik"]), 0.0)
    df = len(parts) - 1
    names = [str(g["group"].iloc[0]) for g in parts]
    result.parameters["equal_spread"] = {"chi2": chi2, "df": df, "p": float(stats.chi2.sf(chi2, df)),
                                         "sigmas": [{"group": nm, "sigma": f["sigma"]} for nm, f in zip(names, fits)]}


def _qq(fit: dict) -> dict:
    """Q–Q остатков: позиции обнаруженных значений — по Каплану–Мейеру для перевёрнутой шкалы."""
    y, below = fit["used"]["y"].to_numpy(float), fit["used"]["below"].to_numpy(bool)
    r = (y - fit["x"] @ fit["beta"]) / fit["sigma"]
    curve = km_curve(pd.DataFrame({"time": -np.round(r, 12), "event": (~below).astype(int)}), 0.05)
    upper = np.concatenate([[1.0], curve["s"][:-1]])
    hit = curve["d"] > 0
    middle = (upper + curve["s"])[hit] / 2
    order = np.argsort(-curve["t"][hit])
    return {"theoretical": stats.norm.ppf(middle)[order].tolist(), "sample": (-curve["t"][hit])[order].tolist()}


def _notes(result: StatResult, frame: pd.DataFrame, levels: list[str], spare: int) -> None:
    par = result.parameters
    gone = [g["group"] for g in par["groups"] if g["below"] == g["n"]]
    many = [g["group"] or par["value_name"] for g in par["groups"] if _MAX_SHARE < g["share"] < 1]
    if gone:
        result.add_warning("censored_all_below", f"Все значения ниже предела: {', '.join(gone)}", Severity.WARNING,
                           params={"groups": ", ".join(gone)})
    if many:
        result.add_warning("censored_mostly_below", f"Ниже предела больше 80% значений: {', '.join(many)}", Severity.WARNING,
                           params={"groups": ", ".join(many), "max": round(100 * _MAX_SHARE)})
    if spare < _SMALL_DF:
        result.add_warning("censored_small", f"Данных мало (n − p = {spare}): σ занижена, P немного меньше верных",
                           Severity.WARNING, params={"df": spare, "min": _SMALL_DF})
    spread = par.get("equal_spread")
    if spread and spread["p"] < par["alpha"]:
        result.add_warning("censored_unequal_spread", "Разброс в группах разный: общая σ не подходит", Severity.WARNING)
