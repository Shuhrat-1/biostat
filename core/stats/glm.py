"""Обобщённые линейные модели для долей, счётов и непрерывного отклика (гл. 18 книги).

``glm_analysis`` — биномиальная GLM (число успехов из m испытаний; связь logit,
probit или cloglog), пуассоновская GLM (счёты; связь log) и GLM для положительного
непрерывного отклика: гамма, обратное гауссовское, Твиди с нулями (связь log по
умолчанию; см. ``glm_continuous``). Объясняющие члены:
структурный фактор (блок) первым — внутриблочный анализ (стр. 491, 510), до
двух факторов и ковариата (с преобразованием, например ln(доза + 0.1)).

- ANODEV (Tables 18.2–18.4): модель, остаток, общее отклонение; при оценённой
  дисперсии — отношения отклонений с F, иначе χ².
- Сверхдисперсия: остаточное отклонение против χ²(ResDF); φ̂ = ResDev/ResDF или
  по Пирсону (стр. 489); φ̂ < 1 не используется (стр. 493); для бинарных данных
  φ не оценивается (стр. 501).
- Последовательные ANODEV в двух порядках факторов (Table 18.7): в GLM
  ортогональные в линейной модели члены неортогональны.
- Параметры с SE·√φ (z или t на ResDF), предсказания на шкале предиктора с ДИ
  и обратным преобразованием, средние «до» и «после» обратного преобразования
  (Example 18.2E), отношения (log) и отношения шансов (logit) уровней
  (Example 18.3C), стандартизованные остатки отклонения (стр. 495).

Оценивание — statsmodels GLM (IRLS, максимальное правдоподобие).
"""

from __future__ import annotations

import warnings
from itertools import combinations, product

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tools.sm_exceptions import DomainWarning

from core.numtext import parse_numbers
from core.report.schema import Estimate, Severity, StatResult
from core.stats import residuals
from core.stats.ancova import Terms, _frame, _label, x_levels
from core.stats.factorial import _new_result
from core.stats.glm_continuous import CONTINUOUS, tweedie_family, tweedie_profile
from core.stats.guards import refuse_constant
from core.stats.label_response import label_values, merge_notes
from core.stats.mixed import _column_label, fixed_design
from core.stats.regression_checks import _transform_column
from core.stats.unbounded import (
    Unbounded,
    at_limit,
    comparable,
    find_unbounded,
    finite_plane,
    hide,
    hide_unbounded,
    on_plane,
    rows_at_limit,
    unbounded,
)

LINKS = {"binomial": ("logit", "probit", "cloglog"), "poisson": ("log",),
         "gamma": ("log", "inverse", "identity"),
         "inverse_gaussian": ("log", "inverse_squared", "identity"), "tweedie": ("log",)}
_DISPERSIONS = ("auto", "fixed", "deviance", "pearson")
_YES_NO = ("yes", "no")
_GRID = 101
_SLOTS = {"blk": "block", "A": "factor_a", "B": "factor_b", "x": "covariate"}
_ALL_FACTORS = ("blk", "A", "B", "lof")
_SELECTIONS = ("none", "backward")


# --- Семейство и подгонка ------------------------------------------------------


def _family(distribution: str, link: str, var_power: float = 1.5) -> sm.families.Family:
    """Распределение и функция связи statsmodels; var_power — степень p Твиди."""
    lk = sm.families.links
    links = {"logit": lk.Logit, "probit": lk.Probit, "cloglog": lk.CLogLog, "log": lk.Log,
             "inverse": lk.InversePower, "identity": lk.Identity,
             "inverse_squared": lk.InverseSquared}
    if distribution == "tweedie":
        return tweedie_family(var_power, links[link]())
    family = {"binomial": sm.families.Binomial, "poisson": sm.families.Poisson,
              "gamma": sm.families.Gamma, "inverse_gaussian": sm.families.InverseGaussian}
    return family[distribution](link=links[link]())


def glm_fit(frame: pd.DataFrame, x: np.ndarray, family: sm.families.Family) -> dict:
    """МП-оценки, ковариация при φ = 1, отклонение, χ² Пирсона, η и μ."""
    y = frame["y"].to_numpy(float)
    binomial = "m" in frame
    endog = np.column_stack([y, frame["m"] - y]) if binomial else y
    offset = frame["off"].to_numpy(float) if "off" in frame else None
    # Столбцы плана — ортонормированные: рядом с [1] ковариата в тысячах (год, высота) портила сходимость.
    q, r = np.linalg.qr(x)
    res = _irls((endog, q, family, offset), None if binomial else y)
    back = np.linalg.inv(r)
    beta = back @ np.asarray(res.params)
    scale = frame["m"].to_numpy(float) if binomial else np.ones_like(y)
    eta = q @ np.asarray(res.params) + (0.0 if offset is None else offset)
    # (X′WX)⁻¹ без масштаба: у гаммы и Твиди statsmodels уже умножает cov_params на φ̂,
    # а φ здесь задаёт dispersion() — иначе SE умножились бы на √φ дважды.
    return {"res": res, "beta": beta,
            "cov1": back @ _unit_covariance(frame, q, family, res) @ back.T,
            "deviance": float(res.deviance), "pearson": float(res.pearson_chi2),
            "df": len(y) - x.shape[1], "x": x, "eta": eta,
            "mu": np.asarray(res.fittedvalues) * scale, "converged": bool(res.converged)}


def _unit_covariance(frame: pd.DataFrame, x: np.ndarray, family: sm.families.Family, res: object) -> np.ndarray:
    """(X′WX)⁻¹; при бесконечных оценках — только по конечным направлениям."""
    mean, link = np.asarray(res.fittedvalues, dtype=float), family.link
    m = frame["m"].to_numpy(float) if "m" in frame else None
    plane = finite_plane(x, rows_at_limit(frame["y"].to_numpy(float), m, mean, type(link).__name__.lower()))
    if plane is None:
        return np.asarray(res.normalized_cov_params)
    with np.errstate(all="ignore"):
        variance = mean * (1 - mean) / m if m is not None else family.variance(mean)
        weights = np.nan_to_num(1 / (variance * np.asarray(link.deriv(mean)) ** 2), posinf=0.0)
    return on_plane((x * weights[:, None]).T @ x, plane)


def _irls(spec: tuple, y: np.ndarray | None) -> object:
    """IRLS; если старт statsmodels (μ = (y + ȳ)/2) уводит μ за область (обратное гауссовское
    с 1/μ², гамма с 1/μ), — повтор от первого шага R (mustart = y): взвешенный МНК g(y)."""
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore",
                                                over="ignore"):
        # обратная связь у гаммы: μ > 0 не гарантировано — проверка в _analyse_guarded
        warnings.simplefilter("ignore", DomainWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        endog, x, family, offset = spec
        model = sm.GLM(endog, x, family=family, offset=offset)
        try:
            res = model.fit(tol=1e-10, maxiter=200)
            if y is None or np.isfinite(res.deviance):
                return res
        except ValueError:
            if y is None:
                raise
        mu0 = np.clip(y, 1e-8, None)  # первый шаг IRLS в R: μ = y, веса 1/(V(μ)·g′(μ)²)
        z = np.asarray(model.family.link(mu0)) - (0 if offset is None else offset)
        w = np.sqrt(1 / (model.family.variance(mu0) * model.family.link.deriv(mu0) ** 2))
        start = np.linalg.lstsq(model.exog * w[:, None], z * w, rcond=None)[0]
        return model.fit(start_params=start, tol=1e-10, maxiter=200)


class Model:
    """Члены модели: построитель плана, подгонка и отклонение по набору членов."""

    def __init__(self, frame: pd.DataFrame, factors: list[str], variates: list[str],
                 family: sm.families.Family) -> None:
        self.terms = Terms(frame, factors, variates)
        self.frame, self.family = frame, family
        self.continuous = isinstance(family, (sm.families.Gamma, sm.families.InverseGaussian,
                                              sm.families.Tweedie))
        self._cache: dict[tuple, dict] = {}
        self.lof_x = (frame.groupby("lof")["x"].first().to_dict() if "lof" in frame else {})

    def fit(self, terms: list[tuple[str, ...]]) -> dict:
        """Подгонка [1] + члены без вырожденных столбцов (кэш по набору членов)."""
        key = tuple(terms)
        if key not in self._cache:
            x, info = fixed_design(self.terms, terms)
            self._cache[key] = {**glm_fit(self.frame, x, self.family), "info": info,
                                "terms": list(terms)}
        return self._cache[key]


# --- Дисперсия и ANODEV ---------------------------------------------------------


def dispersion(fit: dict, mode: str, binary: bool, alpha: float,
               continuous: bool = False) -> dict:
    """Проверка сверхдисперсии и выбор φ (стр. 488–489, 492–493, 501).

    Непрерывный отклик (гамма, обратное гауссовское, Твиди): φ — параметр масштаба,
    оценивается всегда (по Пирсону, как summary.glm в R; по отклонению — по выбору).
    """
    df = fit["df"]
    est = {"deviance": fit["deviance"] / df, "pearson": fit["pearson"] / df} if df > 0 else {}
    if continuous:
        source = "deviance" if mode == "deviance" else "pearson"
        phi = est.get(source, float("nan"))
        return {"phi": phi, "estimated": True, "source": source,
                "p_overdispersion": float("nan"), "deviance_estimate": est.get("deviance"),
                "pearson_estimate": est.get("pearson"), "underdispersion": False}
    p_over = float(stats.chi2.sf(fit["deviance"], df)) if df > 0 else float("nan")
    if binary or mode == "fixed" or not est:
        phi, source = 1.0, "fixed"
    elif mode == "auto":
        phi, source = (est["deviance"], "deviance") if p_over < alpha else (1.0, "fixed")
    else:
        phi, source = est[mode], mode
    under = phi < 1
    if under:
        phi, source = 1.0, "fixed"
    return {"phi": phi, "estimated": source != "fixed", "source": source, "p_overdispersion":
            p_over, "deviance_estimate": est.get("deviance"), "pearson_estimate":
            est.get("pearson"), "underdispersion": under}


def _test(dev: float, df: int, disp: dict, res_df: int) -> dict:
    """Изменение отклонения: χ²(df) при φ = 1, иначе отношение отклонений с F(df, ResDF)."""
    row = {"df": df, "deviance": dev, "mean_deviance": dev / df}
    if disp["estimated"]:
        f = dev / df / disp["phi"]
        row.update({"F": f, "p": float(stats.f.sf(f, df, res_df))})
    else:
        row["p"] = float(stats.chi2.sf(dev, df))
    return row


def anodev(model: Model, terms: list[tuple[str, ...]], disp: dict) -> list[dict]:
    """Модель, остаток и общее отклонение (Tables 18.3, 18.6, 18.11)."""
    null, full = model.fit([]), model.fit(terms)
    mod_df = null["df"] - full["df"]
    rows = [{"term": "Model", **_test(null["deviance"] - full["deviance"], mod_df, disp,
                                      full["df"])}] if mod_df > 0 else []
    rows.append({"term": "Residual", "df": full["df"], "deviance": full["deviance"],
                 "mean_deviance": full["deviance"] / full["df"] if full["df"] else float("nan")})
    rows.append({"term": "Total", "df": null["df"], "deviance": null["deviance"],
                 "mean_deviance": null["deviance"] / null["df"]})
    return rows


def sequential(model: Model, terms: list[tuple[str, ...]], disp: dict,
               names: dict[str, str]) -> list[dict]:
    """Инкрементные отклонения в заданном порядке против φ полной модели (Table 18.7)."""
    res_df = model.fit(terms)["df"]
    rows, prev = [], model.fit([])
    for k, term in enumerate(terms):
        cur = model.fit(terms[:k + 1])
        df = prev["df"] - cur["df"]
        if df > 0:
            rows.append({"term": "+ " + _label(term, names),
                         **_test(prev["deviance"] - cur["deviance"], df, disp, res_df)})
        prev = cur
    return rows


# --- Параметры и предсказания ---------------------------------------------------


def _scaled_cov(fit: dict, disp: dict) -> np.ndarray:
    """Ковариация оценок с множителем φ (стр. 496)."""
    return fit["cov1"] * disp["phi"]


def _critical(disp: dict, df: int, alpha: float) -> tuple[float, object]:
    """Квантиль и распределение: Normal при φ = 1, t(ResDF) при оценённой φ (стр. 497)."""
    dist = stats.t(df) if disp["estimated"] else stats.norm()
    return float(dist.ppf(1 - alpha / 2)), dist


def parameter_rows(model: Model, fit: dict, disp: dict, names: dict[str, str],
                   alpha: float) -> list[dict]:
    """Оценки first-level-zero с SE, z или t, P и ДИ (Table 18.8)."""
    info, cov = fit["info"], _scaled_cov(fit, disp)
    crit, dist = _critical(disp, fit["df"], alpha)
    labels = ["[1]"] + [_column_label(model.terms, info["owner"][j], j, info, names)
                        for j in info["keep"][1:]]
    rows = []
    for lab, b, v in zip(labels, fit["beta"], np.diag(cov)):
        se = float(np.sqrt(v))
        stat = b / se
        rows.append({"term": lab, "estimate": float(b), "se": se, "statistic": float(stat),
                     "p": float(2 * dist.sf(abs(stat))), "ci_lower": float(b - crit * se),
                     "ci_upper": float(b + crit * se)})
    return rows


def design_rows(model: Model, fit: dict, settings: list[dict[str, object]]) -> list[np.ndarray]:
    """Строки плана для наборов уровней факторов и значений ковариаты (столбцы модели), все разом."""
    probe = Terms.__new__(Terms)
    probe.frame, probe.levels, probe.variates = pd.DataFrame(settings), model.terms.levels, model.terms.variates
    return list(probe.design(fit["terms"])[:, fit["info"]["keep"]])


def _factors_in(fit: dict, candidates: tuple[str, ...]) -> list[str]:
    """Факторы из candidates, входящие в члены модели."""
    return [f for f in candidates if any(f in t for t in fit["terms"])]


def averaged_rows(model: Model, fit: dict, fixed: dict[str, object]) -> list[np.ndarray]:
    """Строки плана для всех уровней прочих факторов модели (ковариата — среднее)."""
    others = [f for f in _factors_in(fit, _ALL_FACTORS) if f not in fixed]
    base = dict(fixed)
    if "x" in model.terms.variates and "x" not in base:
        base["x"] = float(model.frame["x"].mean())
    settings = []
    for combo in product(*(model.terms.levels[f] for f in others)):
        setting = {**base, **dict(zip(others, combo))}
        if "lof" in setting:  # уровень фактора неадекватности задаёт и значение ковариаты
            setting["x"] = model.lof_x[setting["lof"]]
        settings.append(setting)
    return design_rows(model, fit, settings)


def _natural(link: sm.families.links.Link, eta: float, grad: np.ndarray, cov: np.ndarray) -> dict:
    """Обратное преобразование и приближённая SE дельта-методом."""
    value = float(link.inverse(eta))
    g = float(link.inverse_deriv(eta)) * grad
    return {"natural": value, "natural_se": float(np.sqrt(g @ cov @ g))}


def prediction(model: Model, fit: dict, disp: dict, rows: list[np.ndarray], alpha: float) -> dict:
    """Среднее по строкам на шкале предиктора с ДИ и оба варианта обратного преобразования."""
    cov, link = _scaled_cov(fit, disp), model.family.link
    crit, _ = _critical(disp, fit["df"], alpha)
    c = np.mean(rows, axis=0)
    eta, se = float(c @ fit["beta"]), float(np.sqrt(c @ cov @ c))
    etas = np.array([r @ fit["beta"] for r in rows])
    grad = np.mean([float(link.inverse_deriv(e)) * r for e, r in zip(etas, rows)], axis=0)
    out = {"eta": eta, "se": se, "lower": eta - crit * se, "upper": eta + crit * se,
           **_natural(link, eta, c, cov),
           "natural_lower": float(link.inverse(eta - crit * se)),
           "natural_upper": float(link.inverse(eta + crit * se)),
           "mean_after": float(np.mean(link.inverse(etas))),
           "mean_after_se": float(np.sqrt(grad @ cov @ grad))}
    lo, hi = sorted((out["natural_lower"], out["natural_upper"]))
    out.update({"natural_lower": lo, "natural_upper": hi})
    return out


def confounded(fit: dict) -> list[str]:
    """Факторы обработок без единого своего столбца: полностью совпали с другими членами."""
    return [f for f in ("A", "B") if fit["info"]["index"].get((f,)) == []]


def note_confounded(fit: dict, names: dict[str, str], result: StatResult) -> None:
    """Сказать, что влияние фактора отдельно не оценить; средние по нему не выводятся."""
    if lost := ", ".join(names[f] for f in confounded(fit)):
        result.add_warning("glm_confounded", f"Фактор полностью совпадает с другими членами "
                           f"модели, отдельно его влияние не оценить: {lost}.", Severity.WARNING,
                           params={"terms": lost})


def factor_predictions(model: Model, fit: dict, disp: dict, names: dict[str, str],
                       alpha: float) -> list[dict]:
    """Уровни каждого фактора обработок (и их комбинации), усреднённые по блокам (Example 18.2E)."""
    lost = confounded(fit)
    factors = [f for f in _factors_in(fit, ("A", "B", "lof")) if f not in lost]
    sets = [(f,) for f in factors] + ([("A", "B")] if ("A", "B") in fit["terms"] and not lost else [])
    out = []
    for group in sets:
        for combo in product(*(model.terms.levels[f] for f in group)):
            rows = averaged_rows(model, fit, dict(zip(group, combo)))
            out.append({"factor": ".".join(names[f] for f in group), "level": " × ".join(combo),
                        "row": np.mean(rows, axis=0), **prediction(model, fit, disp, rows, alpha)})
    return out


def comparisons(preds: list[dict], fit: dict, disp: dict, link: str, alpha: float,
                limits: Unbounded | None = None) -> list[dict]:
    """Разности уровней на шкале предиктора с ДИ; exp — отношение (log) или шансов (logit).

    Бесконечная разность (limits) — без оценки, SE и ДИ; P — по отношению правдоподобия.
    """
    cov = _scaled_cov(fit, disp)
    crit, dist = _critical(disp, fit["df"], alpha)
    out = []
    for a, b in combinations(preds, 2):
        if a["factor"] != b["factor"]:
            continue
        d = b["row"] - a["row"]
        diff, se = float(d @ fit["beta"]), float(np.sqrt(d @ cov @ d))
        with np.errstate(divide="ignore", invalid="ignore"):  # бесконечная разность: SE может быть нулём
            ratio = float(np.divide(diff, se))
        row = {"factor": a["factor"], "pair": f"{b['level']} − {a['level']}", "difference": diff,
               "se": se, "statistic": ratio, "p": float(2 * dist.sf(abs(ratio))),
               "lower": diff - crit * se, "upper": diff + crit * se}
        if link in ("log", "logit"):
            row.update({"ratio_kind": "ratio" if link == "log" else "odds_ratio",
                        "ratio": float(np.exp(diff)), "ratio_lower": float(np.exp(row["lower"])),
                        "ratio_upper": float(np.exp(row["upper"]))})
        if limits and limits.touches(d):
            hide(row, ())
            row.update(limits.pair(row["pair"], d) if comparable(a, b) else {})
        out.append(row)
    return out


def cell_predictions(model: Model, fit: dict, link: str, limits: Unbounded | None = None) -> list[dict]:
    """Предсказания для всех комбинаций уровней факторов модели (Table 18.9)."""
    factors = _factors_in(fit, _ALL_FACTORS)
    if not factors:
        return []
    out = []
    for combo in product(*(model.terms.levels[f] for f in factors)):
        rows = averaged_rows(model, fit, dict(zip(factors, combo)))
        eta = float(rows[0] @ fit["beta"])
        natural, lost = float(model.family.link.inverse(eta)), limits is not None and limits.touches(rows[0])
        out.append({**dict(zip(factors, combo)), "eta": None if lost else eta,
                    "natural": at_limit(natural, link) if lost else natural})
    return out


def covariate_predictions(model: Model, fit: dict, disp: dict, points: list[float],
                          transform: tuple[str, float], alpha: float, limits: Unbounded | None = None) -> list[dict]:
    """Предсказания при заданных значениях ковариаты (исходная шкала), среднее по факторам."""
    out = []
    for x0 in points:
        w = _transform_value(x0, transform)
        rows = averaged_rows(model, fit, {"x": w})
        row = {"x": float(x0), "x_model": w, **prediction(model, fit, disp, rows, alpha)}
        if limits and limits.touches(np.mean(rows, axis=0)):  # среднее η с группой из одних нулей — −∞
            hide(row, ("x", "x_model"))
        out.append(row)
    return out


def _transform_value(x0: float, transform: tuple[str, float]) -> float:
    """Ковариата на шкале модели: ln, log10 или √ от x + c."""
    kind, c = transform
    funcs = {"none": lambda v: v, "ln": np.log, "log10": np.log10, "sqrt": np.sqrt}
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(funcs[kind](x0 + c)) if kind != "none" else float(x0)


def _curve(model: Model, fit: dict, disp: dict, raw_x: np.ndarray,
           transform: tuple[str, float], alpha: float, limits: Unbounded | None = None) -> dict | None:
    """Кривая на естественной шкале с ДИ по сетке исходной ковариаты (Figs 18.2–18.3); None — не определена."""
    grid = np.linspace(raw_x.min(), raw_x.max(), _GRID)
    rows = covariate_predictions(model, fit, disp, grid.tolist(), transform, alpha, limits)
    if any(r["natural"] is None for r in rows):
        return None
    return {"x": grid.tolist(), "fitted": [r["natural"] for r in rows],
            "lower": [r["natural_lower"] for r in rows],
            "upper": [r["natural_upper"] for r in rows], "eta": [r["eta"] for r in rows]}


def residual_plots(fit: dict, disp: dict, observed: bool = True) -> dict:
    """Стандартизованные остатки отклонения r_D/√(φ(1 − h)) (стр. 495, Figs 18.4, 18.6).

    observed=False — рычаги по весам IRLS (как hatvalues в R): у неканонической связи
    наблюдаемый гессиан может быть отрицательным.
    """
    res = fit["res"]
    h = np.asarray(res.get_influence(observed=observed).hat_matrix_diag)
    return {**residuals.residual_plots(fit["mu"], residuals.standardized(res.resid_deviance, h, disp["phi"])),
            "pearson_residuals": np.asarray(res.resid_pearson).tolist(),
            "leverage": h.tolist()}


# --- Подготовка данных ----------------------------------------------------------


def _collect(values: list[float], slots: dict[str, list | None], trials: list | None,
             n_trials: int) -> tuple[pd.DataFrame, int]:
    """Полные строки: успехи/счёты, число испытаний, ковариата и факторы."""
    numeric = {k: v for k, v in (("x", slots["x"]), ("m", trials), ("e", slots.get("e")))
               if v is not None}
    factors = {k: slots[k] for k in ("blk", "A", "B")}
    frame, dropped = _frame(values, numeric, factors)
    if "x" in frame:
        frame["x_raw"] = frame["x"]
    if trials is None and n_trials > 0:
        frame["m"] = float(n_trials)
    if "e" in frame and (frame["e"] > 0).all():
        frame["off"] = np.log(frame["e"])  # смещение log(экспозиция), гл. 18.3 и Exercise 18.10
    return frame, dropped


def usable_trials(distribution: str, trials: list | None, n_trials: int
                  ) -> tuple[list | None, int, bool]:
    """Число испытаний нужно только биномиальной модели; у остальных — не используется
    (третье значение True, если колонка была выбрана и отброшена)."""
    if distribution == "binomial":
        return trials, n_trials, False
    return None, 0, trials is not None


def note_trials_ignored(result: StatResult) -> None:
    result.add_warning("glm_trials_ignored", "Колонка числа испытаний не использована: она нужна "
                       "только биномиальной модели.", Severity.INFO)


def _check_exposure(frame: pd.DataFrame, distribution: str, result: StatResult,
                    link: str = "log") -> bool:
    """Экспозиция (время, площадь, усилие) — смещение log e: связь log, не биномиальная, e > 0."""
    if "e" not in frame:
        return True
    if distribution == "binomial" or link != "log" or "off" not in frame:
        result.add_warning("glm_bad_exposure", "Экспозиция (смещение log e) — только для "
                           "модели счётов или непрерывного отклика со связью log и только "
                           "положительная.", Severity.ERROR)
        return False
    result.parameters["offset"] = "log(exposure)"
    return True


def _check_response(frame: pd.DataFrame, distribution: str, result: StatResult) -> bool:
    """Целые неотрицательные счёты; для биномиального 0 ≤ y ≤ m, m ≥ 1; непрерывный — см.
    ``_check_continuous``."""
    y = frame["y"].to_numpy(float)
    if distribution in CONTINUOUS:
        return _check_continuous(y, distribution, result)
    if distribution == "binomial" and "m" not in frame:
        result.add_warning("glm_no_trials", "Для биномиальной GLM нужна колонка числа испытаний "
                           "или постоянное число испытаний m.", Severity.ERROR)
        return False
    bad = np.any(y < 0) or (distribution == "binomial" and (
        np.any(frame["m"] < 1) or np.any(y > frame["m"])))
    if bad:
        result.add_warning("glm_bad_response", "Отклик должен быть ≥ 0 (и ≤ m для биномиальной).",
                           Severity.ERROR)
        return False
    share = y / frame["m"].to_numpy(float) if distribution == "binomial" else y
    if np.ptp(share) == 0 and share[0] in (0, 1 if distribution == "binomial" else 0):
        refuse_constant(result, np.zeros(1))  # все доли 0 или 1, все счёты 0: максимум на бесконечности
        return False
    if np.any(y != np.round(y)):
        result.add_warning("glm_non_integer", "Отклик не целый: GLM рассчитана на счёты.",
                           Severity.WARNING)
    return True


def _check_continuous(y: np.ndarray, distribution: str, result: StatResult) -> bool:
    """Гамма и обратное гауссовское — y > 0; Твиди — y ≥ 0 и нужны нули."""
    zeros = int(np.sum(y == 0))
    if np.any(y < 0) or (distribution != "tweedie" and zeros):
        result.add_warning("glm_positive_response", "Для гамма- и обратной гауссовской GLM "
                           f"отклик должен быть > 0 (нулей: {zeros}); отклик с нулями — Твиди.",
                           Severity.ERROR, params={"zeros": zeros})
        return False
    if distribution == "tweedie" and zeros == 0:
        result.add_warning("glm_tweedie_no_zeros", "Нулей нет: Твиди не нужно — гамма-GLM "
                           "проще и даёт то же.", Severity.WARNING)
    if distribution == "tweedie" and zeros:
        result.add_warning("glm_tweedie_zeros", f"Нулей: {zeros}. Твиди считает их настоящими "
                           "нулями (нет организмов, нет урожая); значения ниже предела "
                           "обнаружения — цензурирование, а не Твиди.", Severity.INFO,
                           params={"zeros": zeros, "share": round(zeros / y.size, 3)})
    return True


def _check_terms(frame: pd.DataFrame, factors: list[str], variates: list[str],
                 result: StatResult) -> bool:
    """Хотя бы один объясняющий член; у факторов ≥ 2 уровней; ковариата варьирует."""
    if not [f for f in factors if f != "blk"] and not variates:
        result.add_warning("glm_no_terms", "Нужен фактор обработок или ковариата.", Severity.ERROR)
        return False
    if any(frame[f].nunique() < 2 for f in factors) or (variates and frame["x"].nunique() < 2):
        result.add_warning("factor_one_level", "У фактора один уровень или ковариата постоянна.",
                           Severity.ERROR)
        return False
    return not refuse_saturated(result, len(frame), [frame[f].nunique() for f in factors], len(variates))


def refuse_saturated(result: StatResult, n: int, levels: list[int], n_variates: int) -> bool:
    """Отказ, если уже главных эффектов не меньше, чем строк (фактором выбраны номера или даты)."""
    p = 1 + sum(k - 1 for k in levels) + n_variates
    if p < n:
        return False
    result.add_warning("model_saturated", f"Параметров модели не меньше {p}, а строк {n}: ошибку оценить не по "
                       "чему.", Severity.ERROR, params={"p": p, "n": n})
    return True


def model_terms(factors: list[str], variates: list[str], interactions: bool,
                reverse: bool = False) -> list[tuple[str, ...]]:
    """Блок, ковариата, фактор неадекватности, факторы (A, B или B, A), A.B, ковариата ×
    факторы и неадекватность × факторы (стр. 491, 510)."""
    treat = [f for f in factors if f not in ("blk", "lof")]
    treat = treat[::-1] if reverse else treat
    lof = ["lof"] if "lof" in factors else []
    terms = [("blk",)] if "blk" in factors else []
    terms += [(v,) for v in [*variates, *lof]] + [(f,) for f in treat]
    if interactions:
        terms += [tuple(treat)] if len(treat) == 2 else []
        terms += [(v, f) for v in [*variates, *lof] for f in treat]
    return terms


def contains(small: tuple[str, ...], big: tuple[str, ...]) -> bool:
    """small маргинален big; фактор неадекватности включает ковариату (стр. 510, Table 18.13)."""
    def expand(t: tuple[str, ...]) -> set[str]:
        return set(t) | ({"x"} if "lof" in t else set())
    return small != big and expand(small) <= expand(big)


# --- Метод каталога -------------------------------------------------------------


def glm_analysis(
    values: list[float],
    factor_a: list[str] | None = None,
    factor_b: list[str] | None = None,
    covariate: list | None = None,
    block: list[str] | None = None,
    trials: list | None = None,
    exposure: list | None = None,
    distribution: str = "binomial",
    link: str = "canonical",
    n_trials: int = 0,
    covariate_transform: str = "none",
    covariate_offset: float = 0.0,
    interactions: str = "yes",
    lack_of_fit: str = "no",
    selection: str = "none",
    dispersion_method: str = "auto",
    x_predict: str = "",
    dose_for_p: str = "",
    alpha: float = 0.05,
    success: str = "",
    var_power: float = 0.0,
    column_names: dict[str, str] | None = None,
) -> StatResult:
    """GLM с ANODEV, дисперсией и предсказаниями (гл. 18): биномиальная, пуассоновская, гамма,
    обратная гауссовская, Твиди (var_power = 0 — степень p по профилю правдоподобия).

    Отклик из двух меток («да/нет») — биномиальная модель с m = 1, «успех» — параметр success.
    """
    link = _check_options(distribution, link, dispersion_method, interactions, alpha)
    if lack_of_fit not in _YES_NO or selection not in _SELECTIONS:
        raise ValueError(f"lack_of_fit ∈ {_YES_NO}, selection ∈ {_SELECTIONS}")
    if var_power and not 1 < var_power < 2:
        raise ValueError("var_power: 0 (оценить) или 1 < p < 2")
    m1 = distribution == "binomial" and trials is None and int(n_trials) <= 1
    values, notes = label_values("glm_analysis", values, success, m1)
    if values is None:
        return notes
    if notes is not None:  # метки: исход каждого объекта — одно испытание, m = 1
        n_trials = 1
    slots = {"blk": block, "A": factor_a, "B": factor_b, "x": covariate, "e": exposure}
    trials, n_trials, ignored = usable_trials(distribution, trials, int(n_trials))
    frame, dropped = _collect(values, slots, trials, n_trials)
    factors = [k for k in ("blk", "A", "B") if slots[k] is not None]
    variates = ["x"] if covariate is not None else []
    names = _names(column_names, factors, variates)
    if variates and lack_of_fit == "yes":
        frame["lof"] = x_levels(frame["x_raw"])
        factors.append("lof")
    result = _new_result("glm_analysis", frame, {"alpha": alpha, "transform_kind": "none",
                                                 "offset": 0.0},
                         distribution=distribution, link=link, column_names=names,
                         dispersion_method=dispersion_method, selection=selection)
    merge_notes(notes, result)
    if ignored:
        note_trials_ignored(result)
    if dropped:
        result.add_warning("missing_dropped", f"Удалено строк с пропусками: {dropped}",
                           Severity.INFO)
    ok = (_check_exposure(frame, distribution, result, link)
          and _check_response(frame, distribution, result)
          and _check_terms(frame, factors, variates, result)
          and (not variates or _transform_column(frame, "x", covariate_transform,
                                                 covariate_offset, result)))
    if ok:
        power = (_tweedie_power(frame, (factors, variates), interactions == "yes",
                                float(var_power), result) if distribution == "tweedie" else 1.5)
        model = Model(frame, factors, variates, _family(distribution, link, power))
        spec = {"factors": factors, "variates": variates, "interactions": interactions == "yes",
                "transform": (covariate_transform, covariate_offset), "x_predict": x_predict,
                "raw_x": _raw_covariate(covariate, frame), "dose_for_p": dose_for_p}
        _analyse_guarded(model, spec, names, result)
    return result


def _analyse_guarded(model: Model, spec: dict, names: dict[str, str],
                     result: StatResult) -> None:
    """Связь не log у непрерывного отклика может увести μ за 0: тогда — понятная ошибка."""
    if not model.continuous or result.parameters["link"] == "log":
        _analyse(model, spec, names, result)
        return
    try:
        bad = not np.all(model.fit(model_terms(spec["factors"], spec["variates"],
                                               spec["interactions"]))["mu"] > 0)
    except (ValueError, np.linalg.LinAlgError):
        bad = True
    if bad:
        result.add_warning("glm_link_failed", f"Связь {result.parameters['link']} даёт "
                           "предсказания μ ≤ 0 или подгонка не сходится: выберите связь log.",
                           Severity.ERROR, params={"link": result.parameters["link"]})
        return
    _analyse(model, spec, names, result)


def _names(column_names: dict[str, str] | None, factors: list[str],
           variates: list[str]) -> dict[str, str]:
    """Имена колонок пользователя; фактор неадекватности — «Fac» + имя ковариаты."""
    cn = column_names or {}
    names = {k: cn.get(_SLOTS[k], k) for k in (*factors, *variates)}
    if variates:
        names["lof"] = "Fac" + names["x"]
    return names


def _check_options(distribution: str, link: str, dispersion_method: str, interactions: str,
                   alpha: float, families: tuple[str, ...] = tuple(LINKS)) -> str:
    """Проверка опций; canonical → связь по умолчанию: logit (биномиальное), иначе log."""
    if distribution not in families or dispersion_method not in _DISPERSIONS or \
            interactions not in _YES_NO or not 0 < alpha < 1:
        raise ValueError(f"distribution ∈ {families}, dispersion_method ∈ {_DISPERSIONS}")
    link = LINKS[distribution][0] if link == "canonical" else link
    if link not in LINKS[distribution]:
        raise ValueError(f"link для {distribution}: {LINKS[distribution]}")
    return link


def _tweedie_power(frame: pd.DataFrame, members: tuple[list[str], list[str]],
                   interactions: bool, var_power: float, result: StatResult) -> float:
    """Степень p Твиди: заданная или по профилю правдоподобия полной модели (Dunn & Smyth 2005)."""
    factors, variates = members
    if var_power:
        return var_power
    terms = model_terms(factors, variates, interactions)

    def fit_at(p: float) -> np.ndarray:
        return Model(frame, factors, variates, _family("tweedie", "log", p)).fit(terms)["mu"]

    prof = tweedie_profile(fit_at, frame["y"].to_numpy(float))
    if not prof["ok"]:
        result.add_warning("glm_tweedie_profile_failed", "Профиль правдоподобия по p не "
                           "построен: p = 1.5 по умолчанию; задайте p вручную.", Severity.WARNING)
        return 1.5
    _profile_warnings(prof, result)
    result.parameters["tweedie_profile"] = {
        "p_hat": prof["p_hat"], "ci_lower": prof["ci"][0], "ci_upper": prof["ci"][1],
        "phi_ml": prof["phi_ml"], "loglik": prof["loglik"], "cut": prof["cut"],
        "points": prof["points"]}
    return float(prof["p_hat"])


def _profile_warnings(prof: dict, result: StatResult) -> None:
    """Отброшенные точки профиля (ряд плотности не сошёлся) и максимум на краю сетки."""
    if prof["dropped"]:
        result.add_warning("glm_tweedie_dropped", f"Точек профиля без конечного правдоподобия: "
                           f"{prof['dropped']} (ряд плотности не сошёлся) — отброшены.",
                           Severity.INFO, params={"n": prof["dropped"]})
    if prof["at_edge"]:
        result.add_warning("glm_tweedie_edge", f"Максимум профиля на краю (p = "
                           f"{prof['p_hat']:.2f}): ближе к Пуассону (p → 1) или гамме (p → 2); "
                           "проверьте выбор распределения.", Severity.WARNING,
                           params={"p": round(prof["p_hat"], 2)})


def _raw_covariate(covariate: list | None, frame: pd.DataFrame) -> np.ndarray | None:
    """Ковариата до преобразования (для кривой на исходной шкале)."""
    return None if covariate is None else frame["x_raw"].to_numpy(float)


# --- Анализ и отчёт ---------------------------------------------------------------


def _analyse(model: Model, spec: dict, names: dict[str, str], result: StatResult) -> None:
    """Полная модель: ANODEV, дисперсия, последовательные таблицы, затем отчёт."""
    alpha, mode = result.parameters["alpha"], result.parameters["dispersion_method"]
    terms = model_terms(spec["factors"], spec["variates"], spec["interactions"])
    full = model.fit(terms)
    if not full["converged"]:
        result.add_warning("glm_not_converged", "Итерации IRLS не сошлись: возможно полное "
                           "разделение (доли 0 или 1 в целой группе).", Severity.WARNING)
    note_confounded(full, names, result)
    binary = "m" in model.frame and bool((model.frame["m"] == 1).all())
    disp = dispersion(full, mode, binary, alpha, model.continuous)
    result.parameters.update({
        "terms": [_label(t, names) for t in terms], "anodev": anodev(model, terms, disp),
        "dispersion": disp, "sequential": sequential(model, terms, disp, names)})
    if len([f for f in spec["factors"] if f != "blk"]) == 2:
        rev = model_terms(spec["factors"], spec["variates"], spec["interactions"], reverse=True)
        result.parameters["sequential_reverse"] = sequential(model, rev, disp, names)
    if model.continuous:
        if mode == "fixed":
            result.add_warning("glm_phi_estimated", "Для непрерывного отклика φ — параметр "
                               "масштаба и оценивается всегда (по Пирсону).", Severity.INFO)
    else:
        _dispersion_warnings(disp, binary, mode, result)
    final, final_disp = full, disp
    if result.parameters["selection"] == "backward":
        chosen, steps = backward(model, terms, (mode, binary, alpha), names)
        final = model.fit(chosen)
        final_disp = dispersion(final, mode, binary, alpha, model.continuous)
        result.parameters.update({"selection_steps": steps, "final_terms":
                                  [_label(t, names) for t in chosen],
                                  "final_anodev": anodev(model, chosen, final_disp),
                                  "final_dispersion": final_disp})
    result.parameters["marginal"] = marginal_tests(model, final["terms"], final_disp, names)
    report(model, final, final_disp, spec, names, result)
    if spec["dose_for_p"].strip():
        result.parameters["doses"] = effective_doses(model, final, final_disp, spec, names,
                                                     result)


def _dispersion_warnings(disp: dict, binary: bool, mode: str, result: StatResult) -> None:
    """Сообщения о сверх- и недодисперсии и о бинарных данных."""
    p = disp["p_overdispersion"]
    if binary:
        result.add_warning("glm_binary", "Бинарные данные (m = 1): остаточное отклонение не "
                           "проверяет сверхдисперсию, остатки малоинформативны.")
    elif disp["estimated"]:
        result.add_warning("glm_overdispersion", f"Сверхдисперсия: φ = {disp['phi']:.3f}; тесты — "
                           "по F, SE умножены на √φ.", Severity.INFO,
                           params={"phi": round(disp["phi"], 3), "p": round(p, 4)})
    elif mode == "fixed" and p < result.parameters["alpha"]:
        result.add_warning("glm_overdispersion_ignored", "Остаточное отклонение велико "
                           f"(P = {p:.3g}), а φ зафиксирован = 1: тесты слишком оптимистичны.",
                           params={"p": f"{p:.3g}"})
    if disp["underdispersion"]:
        result.add_warning("glm_underdispersion", "φ̂ < 1 (недодисперсия): φ оставлен = 1.",
                           Severity.INFO)


def _diagnostics(model: Model, fit: dict, disp: dict) -> dict:
    """Ротограмма (счёты), остатки по интервалам (доли) или закон Тейлора и доля нулей
    (непрерывный отклик); всегда — квантильные остатки."""
    from core.stats.glm_plots import binomial_plots, count_plots

    y = model.frame["y"].to_numpy(float)
    if model.continuous:
        return _continuous_diagnostics(model, fit, disp)
    if "m" in model.frame:
        return binomial_plots(y, model.frame["m"].to_numpy(float), fit["mu"])
    return count_plots(y, fit["mu"])


def _treatment_cells(frame: pd.DataFrame) -> list[str] | None:
    """Ячейки факторов обработок (A, A × B) для закона Тейлора и доли нулей."""
    cols = [c for c in ("A", "B") if c in frame]
    if not cols:
        return None
    return frame[cols].astype(str).agg(" × ".join, axis=1).tolist()


def _continuous_diagnostics(model: Model, fit: dict, disp: dict) -> dict:
    """Квантильные остатки, закон Тейлора, доля нулей (Твиди: φ по МП при итоговых μ)."""
    from core.stats.glm_continuous import continuous_plots, phi_ml

    y, fam = model.frame["y"].to_numpy(float), model.family
    if isinstance(fam, sm.families.Tweedie):
        p = float(fam.var_power)
        phi = phi_ml(y, fit["mu"], p)[0]
        return continuous_plots("tweedie", y, fit["mu"], phi,
                                _treatment_cells(model.frame), p) | {"phi_ml": phi}
    name = "gamma" if isinstance(fam, sm.families.Gamma) else "inverse_gaussian"
    return continuous_plots(name, y, fit["mu"], disp["phi"], _treatment_cells(model.frame), None)


def report(model: Model, fit: dict, disp: dict, spec: dict, names: dict[str, str],
           result: StatResult) -> None:
    """Параметры, предсказания, сравнения, кривая и остатки итоговой модели."""
    alpha = result.parameters["alpha"]
    params = parameter_rows(model, fit, disp, names, alpha)
    preds = factor_predictions(model, fit, disp, names, alpha)
    link = result.parameters["link"]

    def refit(x: np.ndarray) -> tuple[float, np.ndarray]:
        reduced = glm_fit(model.frame, x, model.family)
        return reduced["deviance"] - fit["deviance"], reduced["mu"]

    limits = find_unbounded(model, fit, fit["eta"], link, refit, disp)
    hide_unbounded(limits, link, params, preds, result)
    result.parameters.update({
        "parameter_tests": params, "cells": cell_predictions(model, fit, link, limits),
        "comparisons": comparisons(preds, fit, disp, link, alpha, limits),
        "factor_predictions": [{k: v for k, v in p.items() if k != "row"} for p in preds],
        "plots": {**residual_plots(fit, disp, not model.continuous),
                  "glm_diagnostics": _diagnostics(model, fit, disp)}})
    if limits:
        limits.note_few(result)
    if any("x" in t for t in fit["terms"]) and not any("lof" in t for t in fit["terms"]):
        points = parse_numbers(spec["x_predict"])
        result.parameters["predictions"] = covariate_predictions(
            model, fit, disp, points, spec["transform"], alpha, limits)
        if curve := _curve(model, fit, disp, spec["raw_x"], spec["transform"], alpha, limits):
            result.parameters["curve"] = curve
        y = model.frame["y"] / model.frame.get("m", 1.0)
        result.parameters["points"] = {"x": spec["raw_x"].tolist(), "y": y.tolist()}
    _statistics(model, fit, disp, result)
    if model.continuous:
        _continuous_summary(model, result)
    for row in (r for r in params if r["estimate"] is not None):
        result.estimates.append(Estimate(name=row["term"], value=row["estimate"],
                                         ci_lower=row["ci_lower"], ci_upper=row["ci_upper"],
                                         ci_level=1 - alpha, std_error=row["se"]))


def _statistics(model: Model, fit: dict, disp: dict, result: StatResult) -> None:
    """Плоские статистики: отклонения, φ, тест модели."""
    null = model.fit([])
    df = null["df"] - fit["df"]
    if df == 0:  # отбор исключил все члены: осталась константа, сравнивать не с чем
        test = {"df": 0, "deviance": 0.0, "p": None}
        result.add_warning("glm_nothing_selected", "Отбор исключил все члены: ни один не "
                           "улучшает модель значимо, осталась только константа.", Severity.INFO)
    else:
        test = _test(null["deviance"] - fit["deviance"], df, disp, fit["df"])
    result.p_value = test["p"]
    result.statistics.update({
        "deviance": fit["deviance"], "df_resid": fit["df"], "null_deviance": null["deviance"],
        "pearson_chi2": fit["pearson"], "phi": disp["phi"],
        "p_overdispersion": disp["p_overdispersion"], "model_deviance": test["deviance"],
        "model_df": test["df"], **({"p_model": test["p"]} if test["p"] is not None else {}),
        **({"F_model": test["F"]} if "F" in test else {})})


def _continuous_summary(model: Model, result: StatResult) -> None:
    """CV = √φ (гамма), p и φ по МП, доли нулей (Твиди), наклон закона Тейлора."""
    gd = result.parameters["plots"]["glm_diagnostics"]
    stats_ = result.statistics
    fam = model.family
    if isinstance(fam, sm.families.Gamma):
        stats_["cv"] = float(np.sqrt(stats_["phi"]))
    if isinstance(fam, sm.families.Tweedie):
        y, cells = model.frame["y"].to_numpy(float), gd.get("zero_share", {}).get("cells", [])
        stats_.update({"var_power": float(fam.var_power), "phi_ml": gd.pop("phi_ml"),
                       "zero_observed": float(np.mean(y == 0))})
        if cells:
            stats_["zero_expected"] = float(sum(c["expected"] * c["n"] for c in cells) / y.size)
    if mv := gd.get("mean_variance"):
        stats_["taylor_slope"] = mv["slope"]
        _taylor_warning(mv, fam, result)


def _taylor_warning(mv: dict, fam: sm.families.Family, result: StatResult) -> None:
    """Наклон закона Тейлора не согласуется со степенью дисперсии выбранного семейства."""
    from core.stats.glm_continuous import family_hint

    power = 2.0 if isinstance(fam, sm.families.Gamma) else (
        float(fam.var_power) if isinstance(fam, sm.families.Tweedie) else 3.0)
    lo, hi = mv["slope_lower"], mv["slope_upper"]
    if np.isfinite(lo) and not lo <= power <= hi:
        result.add_warning("glm_taylor_mismatch", f"Закон Тейлора: наклон lg s² по lg ȳ = "
                           f"{mv['slope']:.2f} (95 % ДИ {lo:.2f}–{hi:.2f}), а модель "
                           f"предполагает {power:g}.", Severity.WARNING,
                           params={"slope": round(mv["slope"], 2), "lower": round(lo, 2),
                                   "upper": round(hi, 2), "power": round(power, 2),
                                   "hint": family_hint(mv["slope"]) or ""})


# --- Отбор членов -----------------------------------------------------------------


def eligible(terms: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    """Члены, доступные для проверки: не блок и не подчлен другого члена (Table 18.13)."""
    return [t for t in terms if t != ("blk",) and not any(contains(t, o) for o in terms)]


def marginal_tests(model: Model, terms: list[tuple[str, ...]], disp: dict,
                   names: dict[str, str]) -> list[dict]:
    """Изменение отклонения при исключении каждого допустимого члена (стр. 493)."""
    fit, rows = model.fit(terms), []
    for t in eligible(terms):
        reduced = model.fit([o for o in terms if o != t])
        df = reduced["df"] - fit["df"]
        if df > 0:
            rows.append({"term": "- " + _label(t, names), "key": t,
                         **_test(reduced["deviance"] - fit["deviance"], df, disp, fit["df"])})
    return rows


def backward(model: Model, terms: list[tuple[str, ...]], options: tuple[str, bool, float],
             names: dict[str, str]) -> tuple[list[tuple[str, ...]], list[dict]]:
    """Обратный отбор по маргинальным тестам с переоценкой φ в каждой модели (Example 18.4)."""
    mode, binary, alpha = options
    current, steps = list(terms), []
    while True:
        fit = model.fit(current)
        disp = dispersion(fit, mode, binary, alpha, model.continuous)
        tests = marginal_tests(model, current, disp, names)
        if not tests:
            break
        worst = max(tests, key=lambda r: r["p"])
        drop = worst["p"] > alpha
        steps.append({"step": len(steps) + 1, "terms": [_label(t, names) for t in current],
                      "phi": disp["phi"], "df_resid": fit["df"], "deviance": fit["deviance"],
                      "tests": [{k: v for k, v in r.items() if k != "key"} for r in tests],
                      "dropped": worst["term"][2:] if drop else None})
        if not drop:
            break
        current.remove(worst["key"])
    return current, steps


# --- Доза для заданной вероятности (LD50) --------------------------------------------


def fieller_ratio(num: float, den: float, v_nn: float, v_dd: float, v_nd: float,
                  crit: float) -> tuple[float, float] | None:
    """Пределы Филлера для num/den; None — интервал неограничен (g ≥ 1)."""
    g = crit ** 2 * v_dd / den ** 2
    if g >= 1:
        return None
    rho = num / den
    centre = rho - g * v_nd / v_dd
    half = crit / abs(den) * np.sqrt(max(v_nn - 2 * rho * v_nd + rho ** 2 * v_dd
                                         - g * (v_nn - v_nd ** 2 / v_dd), 0.0))
    return (centre - half) / (1 - g), (centre + half) / (1 - g)


def _inverse_transform(w: float, transform: tuple[str, float]) -> float:
    """Ковариата с шкалы модели обратно на исходную."""
    kind, c = transform
    inverse = {"none": lambda v: v, "ln": np.exp, "log10": lambda v: 10 ** v,
               "sqrt": lambda v: v ** 2 if v >= 0 else float("nan")}
    value = inverse[kind](w)
    return float(value - c) if kind != "none" else float(value)


def _dose_rows(model: Model, fit: dict, disp: dict, rows0: list[np.ndarray],
               rows1: list[np.ndarray], p: float, spec: dict, crit: float) -> dict:
    """η(w) = a + b·w для группы; w₀ = (g(p) − a)/b с пределами Филлера (стр. 502)."""
    cov = _scaled_cov(fit, disp)
    r0, r1 = np.mean(rows0, axis=0), np.mean(rows1, axis=0)
    d = r1 - r0
    a, b = float(r0 @ fit["beta"]), float(d @ fit["beta"])
    target = float(model.family.link(np.array([p]))[0])
    limits = fieller_ratio(target - a, b, float(r0 @ cov @ r0), float(d @ cov @ d),
                           -float(r0 @ cov @ d), crit)
    w0 = (target - a) / b
    out = {"p": p, "dose_model": w0, "dose": _inverse_transform(w0, spec["transform"]),
           "intercept": a, "slope": b}
    if limits:
        lo, hi = sorted(_inverse_transform(v, spec["transform"]) for v in limits)
        out.update({"model_lower": limits[0], "model_upper": limits[1], "lower": lo, "upper": hi})
    return out


def effective_doses(model: Model, fit: dict, disp: dict, spec: dict, names: dict[str, str],
                    result: StatResult) -> list[dict]:
    """Доза для вероятностей p по группам факторов обработок (усреднение по блокам)."""
    terms = fit["terms"]
    if result.parameters["distribution"] != "binomial" or ("x",) not in terms or \
            any("lof" in t for t in terms):
        result.add_warning("glm_dose_unavailable", "Доза для заданной вероятности считается для "
                           "биномиальной модели с ковариатой без фактора неадекватности.")
        return []
    crit, _ = _critical(disp, fit["df"], result.parameters["alpha"])
    groups = _factors_in(fit, ("A", "B"))
    touches = unbounded(model, fit, fit["eta"], result.parameters["link"])
    out = []
    for combo in product(*(model.terms.levels[f] for f in groups)):
        fixed = dict(zip(groups, combo))
        rows0 = averaged_rows(model, fit, {**fixed, "x": 0.0})
        rows1 = averaged_rows(model, fit, {**fixed, "x": 1.0})
        for p in parse_numbers(spec["dose_for_p"]):
            if not 0 < p < 1:
                raise ValueError("Вероятности для дозы — в (0, 1)")
            if touches and any(touches(np.mean(r, axis=0)) for r in (rows0, rows1)):
                row = {"p": p, "dose_model": None, "dose": None}  # группа из одних нулей: доза не определена
            else:
                row = _dose_rows(model, fit, disp, rows0, rows1, p, spec, crit)
            out.append({"group": " × ".join(combo) or "all", **row})
    if any(("x", f) in terms for f in groups):
        result.add_warning("glm_dose_nonparallel", "Наклоны по ковариате различаются между "
                           "группами: одна доза не описывает различия (стр. 502).")
    return out
