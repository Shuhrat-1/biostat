"""Модели счётов сверх Пуассона (гл. 18.3.4 книги).

``count_regression`` — регрессия счётов методом максимального правдоподобия
(statsmodels): пуассоновская, отрицательная биномиальная NB2 (Var = μ + αμ²,
кластеризация), с нулевым раздуванием (ZIP, ZINB: доля «структурных» нулей π с
постоянной вероятностью). Объясняющие члены — как в glm_analysis (блок первым,
до двух факторов, ковариата), смещение log(экспозиция). Выход: параметры с SE
(z), α или π, LR-тесты модели и членов, AIC/BIC, сравнение с пуассоновской
моделью (LR: α = 0 и π = 0 на границе — P по смеси χ²), наблюдённые и ожидаемые нули, средние
по уровням факторов и отношения средних.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats
from scipy.linalg import block_diag
from statsmodels.discrete.count_model import (
    ZeroInflatedNegativeBinomialP,
    ZeroInflatedPoisson,
)

from core.report.schema import Estimate, Severity, StatResult
from core.stats.ancova import _label
from core.stats.basis import orthonormal
from core.stats.factorial import _new_result
from core.stats.glm import (
    Model,
    _check_exposure,
    _check_response,
    _check_terms,
    _collect,
    _names,
    comparisons,
    eligible,
    factor_predictions,
    model_terms,
    note_confounded,
    parameter_rows,
)
from core.stats.mixed import fixed_design
from core.stats.regression_checks import _transform_column
from core.stats.unbounded import find_unbounded, finite_plane, hide_unbounded, on_plane, rows_at_limit

COUNT_MODELS = ("negbin", "zip", "zinb", "poisson")
_FIXED = {"phi": 1.0, "estimated": False}


def _optimize(model_name: str, y: np.ndarray, z: np.ndarray, kw: dict, start: np.ndarray | None) -> Any:
    """Максимум log L на ортонормированном плане; старт пуассоновской и NB — от IRLS."""
    if model_name in ("poisson", "negbin"):
        irls = sm.GLM(y, z, family=sm.families.Poisson(), **kw).fit(maxiter=100, tol=1e-10)
    if model_name == "poisson":
        return _poisson(sm.Poisson(y, z, **kw), np.asarray(irls.params), np.asarray(irls.mu))
    if model_name == "negbin":
        mu = np.asarray(irls.mu)
        moment = float((((y - mu) ** 2 / mu - 1) / mu).sum() / max(irls.df_resid, 1))
        return sm.NegativeBinomial(y, z, loglike_method="nb2", **kw).fit(
            start_params=np.r_[irls.params, max(moment, 0.05)], disp=False, maxiter=500, method="bfgs", gtol=1e-8)
    if model_name == "zinb":
        start = _zinb_start(y, z, kw.get("offset", 0.0), start)
    cls = ZeroInflatedPoisson if model_name == "zip" else ZeroInflatedNegativeBinomialP
    extra = {} if model_name == "zip" else {"p": 2}
    return cls(y, z, exog_infl=np.ones((len(y), 1)), inflation="logit", **extra, **kw).fit(
        start_params=start, disp=False, maxiter=2000, method="bfgs", gtol=1e-8)


def _poisson(model: Any, params: np.ndarray, mean: np.ndarray) -> Any:
    """Шаги Ньютона от IRLS; рядом с группой из одних нулей — сама точка IRLS, она уже в максимуме.

    Гессиан там почти вырожден, и шаг Ньютона на компьютере проходил, а в браузере давал NaN (26.12.2026).
    """
    if finite_plane(model.exog, rows_at_limit(model.endog, None, mean, "log")) is None:
        return model.fit(start_params=params, disp=False, maxiter=200)
    return SimpleNamespace(params=params, llf=float(model.loglike(params)), model=model, mle_retvals={"converged": True})


def _zinb_start(y: np.ndarray, z: np.ndarray, offset: np.ndarray | float, start: np.ndarray) -> np.ndarray:
    """Максимум log L ZINB по log α: шаг BFGS по самому α попадал в α < 0, и модель отклонялась зря."""
    zero = y == 0

    def loss(par: np.ndarray) -> float:
        size, mu = np.exp(-par[-1]), np.exp(np.clip(z @ par[1:-1] + offset, -700, 700))
        log_p = stats.nbinom.logpmf(y, size, size / (size + mu))
        value = np.where(zero, np.logaddexp(par[0], log_p), log_p).sum() - len(y) * np.logaddexp(0, par[0])
        return -float(value) if np.isfinite(value) else 1e300

    fits = [optimize.minimize(loss, np.r_[g, start[1:-1], a], method="L-BFGS-B", options={"ftol": 1e-14, "gtol": 1e-7},
                              bounds=[(-30, 30), *[(None, None)] * z.shape[1], (-14, 6)])
            for g, a in ((start[0], np.log(max(start[-1], 1e-3))), (float(np.log(zero.mean() + 0.1)), -1.0))]
    best = min(fits, key=lambda f: f.fun).x
    return np.r_[best[:-1], np.exp(best[-1])]


def _ml_fit(model_name: str, y: np.ndarray, x: np.ndarray, offset: np.ndarray | None,
            start: np.ndarray | None = None) -> dict:
    """ML-подгонка; разделяет параметры среднего, α и логит π (старт ZI — от базовой модели)."""
    z, back = orthonormal(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _optimize(model_name, y, z, {"offset": offset} if offset is not None else {}, start)
    raw, p = np.asarray(res.params), x.shape[1]
    try:
        plane = _finite_parameters(model_name, res, y, z, offset)
        if model_name == "zip":
            cov = _zip_covariance(res, plane)
        else:
            cov = np.asarray(res.cov_params()) if plane is None else on_plane(-np.asarray(res.model.hessian(raw)), plane)
        ok = bool(np.all(np.isfinite(np.diag(cov))) and np.all(np.diag(cov) >= 0))
    except (ValueError, np.linalg.LinAlgError):
        cov, ok = np.full((raw.size, raw.size), np.nan), False
    converged = ok and (bool(res.mle_retvals.get("converged", True)) or _at_maximum(res, cov))
    infl = 1 if model_name in ("zip", "zinb") else 0
    mean, unscale = slice(infl, infl + p), np.eye(raw.size)
    unscale[mean, mean] = back
    params, cov = unscale @ raw, unscale @ cov @ unscale.T
    return {"raw": raw, "beta": params[mean], "cov1": cov[mean, mean], "llf": float(res.llf),
            "n_par": raw.size, "df": len(y) - raw.size, "params": params, "cov": cov,
            "infl": infl, "p": p, "converged": converged}


def _finite_parameters(name: str, res: object, y: np.ndarray, x: np.ndarray, offset: np.ndarray | None) -> np.ndarray | None:
    """Направления с конечной оценкой среди всех параметров (логит π, среднее, α); None — конечны все."""
    raw, infl = np.asarray(res.params), 1 if name in ("zip", "zinb") else 0
    p = x.shape[1]
    mean = np.exp(x @ raw[infl:infl + p] + (0.0 if offset is None else offset))
    plane = finite_plane(x, rows_at_limit(y, None, mean, "log"))
    if plane is None:
        return None
    return block_diag(np.eye(infl), plane, np.eye(raw.size - infl - p))


def _zip_covariance(res: object, plane: np.ndarray | None = None) -> np.ndarray:
    """Обратная наблюдаемая информация по разностям точного градиента.

    Гессиан ZeroInflatedPoisson в statsmodels приближённый: SE занижены на 0.1–0.4 % (сверка с R,
    22.12.2026). Шаг — доля SE; план ортонормирован, поэтому сдвиги по параметрам почти независимы.
    """
    params = np.asarray(res.params)
    if plane is None:
        plane, rough = np.eye(params.size), np.asarray(res.cov_params())
    else:
        rough = np.linalg.inv(-plane.T @ np.asarray(res.model.hessian(params)) @ plane)
    step = 1e-3 * np.sqrt(np.abs(np.diag(rough)))
    if not np.all(np.isfinite(step) & (step > 0)):
        return plane @ rough @ plane.T
    columns = [plane.T @ (res.model.score(params + s * d) - res.model.score(params - s * d)) / (2 * s)
               for d, s in zip(plane.T, step)]
    hessian = np.column_stack(columns)
    return plane @ np.linalg.inv(-(hessian + hessian.T) / 2) @ plane.T


def _at_maximum(res: object, cov: np.ndarray) -> bool:
    """Максимум найден, хотя BFGS остановился с флагом «потеря точности».

    Мера — выигрыш log L от ещё одного шага Ньютона, ½·gᵀVg (g — градиент, V — ковариация): она не
    зависит от единиц ковариаты. Меньше 1e-6 — оценки сдвинулись бы не больше чем на ~0.001 SE.
    """
    g = np.asarray(res.model.score(res.params), dtype=float)
    return bool(np.all(np.isfinite(g)) and 0 <= 0.5 * g @ cov @ g < 1e-6)


def _at_poisson_limit(fit: dict, pois: dict, y: np.ndarray) -> dict:
    """NB с максимумом на границе α = 0 — это модель Пуассона: её оценки и SE, у α только ноль.

    BFGS подходит к α = 0 сколько угодно близко, и ковариация там то считается, то нет: 25.12.2026 на одних
    данных SE всех коэффициентов были в браузере и пропадали на компьютере.
    """
    mu = np.exp(_eta(pois))
    even = ((y - mu) ** 2 - y).sum() <= 0  # производная log L по α в нуле, умноженная на 2
    gain = fit["llf"] - pois["llf"]
    if not (abs(gain) < 1e-3 or (even and not gain > 0)):
        return fit
    p = pois["p"]
    cov = np.zeros((p + 1, p + 1))
    cov[:p, :p] = pois["cov"]
    return {**pois, "raw": np.r_[pois["raw"], 0.0], "params": np.r_[pois["params"], 0.0], "cov": cov, "limit": True,
            "n_par": p + 1, "df": pois["df"] - 1}


_SIMPLER = {"zip": "poisson", "zinb": "negbin", "negbin": "poisson"}


class CountModel(Model):
    """План по членам (как в GLM) и ML-подгонка выбранной модели счётов."""

    def __init__(self, frame: pd.DataFrame, factors: list[str], variates: list[str],
                 model_name: str) -> None:
        super().__init__(frame, factors, variates, sm.families.Poisson())
        self.model_name = model_name

    def fit(self, terms: list[tuple[str, ...]], model_name: str | None = None) -> dict:
        """Подгонка [1] + члены (кэш по модели и набору членов)."""
        name = model_name or self.model_name
        key = (name, tuple(terms))
        if key not in self._cache:
            x, info = fixed_design(self.terms, terms)
            base = _SIMPLER.get(name)
            self._cache[key] = {**self.fit_design(x, name, self.fit(terms, base) if base else None), "info": info,
                                "terms": list(terms)}
        return self._cache[key]

    def fit_design(self, x: np.ndarray, name: str, base: dict | None = None) -> dict:
        """Подгонка по готовому плану; base — подгонка более простой модели (старт и предел α = 0)."""
        off = self.frame["off"].to_numpy(float) if "off" in self.frame else None
        if base is None and name in _SIMPLER:
            base = self.fit_design(x, _SIMPLER[name])
        y = self.frame["y"].to_numpy(float)
        start = np.r_[-3.0, base["raw"]] if name in ("zip", "zinb") else None  # π ≈ 0.05 и параметры базовой модели
        fit = {**_ml_fit(name, y, x, off, start), "x": x, "off": off}
        return {**_at_poisson_limit(fit, base, y), "x": x, "off": off} if name == "negbin" else fit


def _lr(full: dict, reduced: dict) -> dict:
    """LR = 2(ℓ₁ − ℓ₀) против χ²(Δ параметров)."""
    df = full["n_par"] - reduced["n_par"]
    lr = max(2 * (full["llf"] - reduced["llf"]), 0.0)
    return {"df": df, "lr": float(lr), "p": float(stats.chi2.sf(lr, df)) if df > 0 else 1.0}


def _extra_parameters(fit: dict, model_name: str, alpha: float) -> dict:
    """α (NB, ключ nb_alpha) и π = logit⁻¹(γ) (ZI) с ДИ; ДИ π — обратным преобразованием."""
    out, crit = {}, float(stats.norm.ppf(1 - alpha / 2))
    params, cov = fit["params"], fit["cov"]
    if model_name in ("negbin", "zinb"):
        a, se = float(params[-1]), None if fit.get("limit") else float(np.sqrt(cov[-1, -1]))
        out["nb_alpha"] = {"estimate": a, "se": se}
    if fit["infl"]:
        g, se = float(params[0]), float(np.sqrt(cov[0, 0]))
        expit = stats.logistic.cdf
        out["zero_inflation"] = {"logit": g, "se": se, "pi": float(expit(g)),
                                 "lower": float(expit(g - crit * se)),
                                 "upper": float(expit(g + crit * se))}
    return out


def _eta(fit: dict) -> np.ndarray:
    """Линейный предиктор строк вместе со смещением."""
    return fit["x"] @ fit["beta"] + (0.0 if fit["off"] is None else fit["off"])


def expected_zeros(fit: dict, model_name: str) -> float:
    """Σ P(y = 0): Пуассон e^(−μ), NB2 (1 + αμ)^(−1/α), с раздуванием π + (1 − π)P₀."""
    mu = np.exp(_eta(fit))
    if model_name in ("negbin", "zinb") and not fit.get("limit"):
        a = fit["params"][-1]
        p0 = (1 + a * mu) ** (-1 / a)
    else:
        p0 = np.exp(-mu)
    if fit["infl"]:
        pi = stats.logistic.cdf(fit["params"][0])
        p0 = pi + (1 - pi) * p0
    return float(p0.sum())


# --- Метод каталога -------------------------------------------------------------


def count_regression(
    values: list[float],
    factor_a: list[str] | None = None,
    factor_b: list[str] | None = None,
    covariate: list | None = None,
    block: list[str] | None = None,
    exposure: list | None = None,
    model: str = "negbin",
    covariate_transform: str = "none",
    covariate_offset: float = 0.0,
    interactions: str = "yes",
    alpha: float = 0.05,
    column_names: dict[str, str] | None = None,
) -> StatResult:
    """Отрицательная биномиальная и модели с нулевым раздуванием для счётов (стр. 512)."""
    if model not in COUNT_MODELS or interactions not in ("yes", "no") or not 0 < alpha < 1:
        raise ValueError(f"model ∈ {COUNT_MODELS}, interactions ∈ (yes, no)")
    slots = {"blk": block, "A": factor_a, "B": factor_b, "x": covariate, "e": exposure}
    frame, dropped = _collect(values, slots, None, 0)
    factors = [k for k in ("blk", "A", "B") if slots[k] is not None]
    variates = ["x"] if covariate is not None else []
    names = _names(column_names, factors, variates)
    result = _new_result("count_regression", frame, {"alpha": alpha, "transform_kind": "none",
                                                     "offset": 0.0},
                         model=model, link="log", column_names=names)
    if dropped:
        result.add_warning("missing_dropped", f"Удалено строк с пропусками: {dropped}",
                           Severity.INFO)
    ok = (_check_exposure(frame, "poisson", result)
          and _check_response(frame, "poisson", result)
          and _check_terms(frame, factors, variates, result)
          and (not variates or _transform_column(frame, "x", covariate_transform,
                                                 covariate_offset, result)))
    if ok:
        cm = CountModel(frame, factors, variates, model)
        _fill(cm, model_terms(factors, variates, interactions == "yes"), names, result)
    return result


_FIT_FAILED = ("Модель не подгоняется: разброс ненулевых счётов не больше пуассоновского (α → 0) "
               "или их слишком мало. Возьмите модель проще: ZIP или NB.")


def _degenerate(fit: dict, model_name: str) -> bool:
    """Подгонка без смысла: log L или β не конечны, α модели NB не положителен."""
    bad = not np.isfinite(fit["llf"]) or not np.all(np.isfinite(fit["beta"]))
    return bad or (model_name in ("negbin", "zinb") and not fit["params"][-1] > 0 and not fit.get("limit"))


def _fill(cm: CountModel, terms: list[tuple[str, ...]], names: dict[str, str],
          result: StatResult) -> None:
    """Подгонка, тесты, параметры, сравнение с Пуассоном, нули и средние уровней."""
    alpha, name = result.parameters["alpha"], cm.model_name
    fit, null = cm.fit(terms), cm.fit([])
    if _degenerate(fit, name):  # α < 0, π = 1, log L = nan: оценок нет, а не числа ~1e255
        result.add_warning("count_fit_failed", _FIT_FAILED, Severity.ERROR)
        return
    if fit["infl"] and stats.logistic.cdf(fit["params"][0]) < 1e-4:
        result.add_warning("count_no_zero_inflation", "Доля структурных нулей π → 0: нулевого "
                           "раздувания нет, используй модель без него.")
    elif not fit["converged"]:
        result.add_warning("count_not_converged", "Оптимизация не сошлась: оценки ненадёжны "
                           "(мало ненулевых счётов или избыточная модель).", Severity.WARNING)
    note_confounded(fit, names, result)
    _count_statistics(cm, fit, null, result)
    params = parameter_rows(cm, fit, _FIXED, names, alpha)
    preds = factor_predictions(cm, fit, _FIXED, names, alpha)

    def refit(x: np.ndarray) -> tuple[float, np.ndarray]:
        reduced = cm.fit_design(x, name)
        return 2 * (fit["llf"] - reduced["llf"]), np.exp(_eta(reduced))

    limits = find_unbounded(cm, fit, _eta(fit), "log", refit, _FIXED)
    hide_unbounded(limits, "log", params, preds, result)
    result.parameters.update({
        "parameter_tests": params, **_extra_parameters(fit, name, alpha),
        "term_tests": [{"term": "- " + _label(t, names), **_lr(fit, cm.fit([o for o in terms
                                                                            if o != t]))}
                       for t in eligible(terms)],
        "factor_predictions": [{k: v for k, v in p.items() if k != "row"} for p in preds],
        "comparisons": comparisons(preds, fit, _FIXED, "log", alpha, limits),
        "plots": {"glm_diagnostics": _diagnostics(cm, fit)}})
    if limits:
        limits.note_few(result)
    if name != "poisson":
        _versus_poisson(cm, terms, fit, name, result)
    for row in (r for r in params if r["estimate"] is not None):
        result.estimates.append(Estimate(name=row["term"], value=row["estimate"],
                                         ci_lower=row["ci_lower"], ci_upper=row["ci_upper"],
                                         ci_level=1 - alpha, std_error=row["se"]))


def _diagnostics(cm: CountModel, fit: dict) -> dict:
    """Ротограмма и квантильные остатки по распределению выбранной модели."""
    from core.stats.glm_plots import count_plots

    alpha_nb = float(fit["params"][-1]) if cm.model_name in ("negbin", "zinb") and not fit.get("limit") else None
    pi = float(stats.logistic.cdf(fit["params"][0])) if fit["infl"] else 0.0
    return count_plots(cm.frame["y"].to_numpy(float), np.exp(_eta(fit)), alpha_nb, pi)


def _count_statistics(cm: CountModel, fit: dict, null: dict, result: StatResult) -> None:
    """LR модели, log L, AIC, BIC, наблюдённые и ожидаемые нули."""
    test = _lr(fit, null)
    result.p_value = test["p"]
    n = len(cm.frame)
    result.statistics.update({
        "lr_model": test["lr"], "df_model": test["df"], "p_model": test["p"], "loglik": fit["llf"],
        "aic": 2 * fit["n_par"] - 2 * fit["llf"],
        "bic": float(np.log(n) * fit["n_par"] - 2 * fit["llf"]),
        "observed_zeros": int((cm.frame["y"] == 0).sum()),
        "expected_zeros": expected_zeros(fit, cm.model_name)})


def _boundary_p(test: dict, pois: dict) -> float:
    """P при нулевых значениях на границе. Один параметр — P(χ²₁)/2; α и π вместе — ½·P(χ²₁) + w·P(χ²₂).

    w — вероятность, что обе оценки положительны, w = ¼ + arcsin(ρ)/2π; ρ — корреляция оценок α и π
    по информации пуассоновской модели (оба параметра объясняют лишние нули, поэтому ρ < 0 и w < ¼)
    [предл.: Self & Liang 1987, случай 7].
    """
    if test["df"] < 2:
        return test["p"] / 2
    mu = np.exp(_eta(pois))
    info_alpha, info_pi = 0.5 * np.sum(mu ** 2), np.sum(np.expm1(mu) - mu)  # ковариация вкладов — тоже Σμ²/2
    weight = 0.25 - np.arcsin(np.sqrt(min(info_alpha / info_pi, 1.0))) / (2 * np.pi)
    return float(0.5 * stats.chi2.sf(test["lr"], 1) + weight * stats.chi2.sf(test["lr"], 2))


def _versus_poisson(cm: CountModel, terms: list[tuple[str, ...]], fit: dict, name: str,
                    result: StatResult) -> None:
    """LR против пуассоновской модели; α = 0 и π = 0 — на границе, P — по смеси χ²."""
    pois = cm.fit(terms, "poisson")
    test = _lr(fit, pois)
    p_half = _boundary_p(test, pois)
    result.statistics.update({"lr_vs_poisson": test["lr"], "df_vs_poisson": test["df"],
                              "p_vs_poisson": p_half, "aic_poisson": 2 * pois["n_par"]
                              - 2 * pois["llf"]})
    if p_half >= result.parameters["alpha"]:
        result.add_warning("count_poisson_sufficient", "Пуассоновская модель не хуже "
                           f"(LR = {test['lr']:.2f}, P = {p_half:.3f}): лишний параметр не нужен.",
                           params={"lr": round(test["lr"], 2), "p": round(p_half, 4)})
