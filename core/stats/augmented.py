"""Augmented RCBD — опыт с неповторёнными сортами (решение 21.12.2026).

Стандарты стоят в каждом блоке, новые сорта — на одной делянке. Ошибка опыта и поправка на
блоки идут только от стандартов [предл.: Federer 1956; Federer & Raghavarao 1975]. Два анализа:

- фиксированный: y = блок + сорт + e. Скорректированное среднее нового сорта — его значение
  минус отклонение блока по стандартам; четыре вида SED; новые против выбранного стандарта —
  Даннетт с точной корреляцией разностей (общий стандарт и общий блок);
- REML: стандарты и блоки фиксированные, новые сорта случайные — σ²g, BLUP, ранги, LRT для
  σ²g = 0 [предл.: Wolfinger et al. 1997].

Стандарт определяется по данным: сорт, который есть во всех блоках. Новый — ровно одна делянка.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import optimize, stats

from core.report.schema import Severity, StatResult
from core.stats.designs import _line, _sequential, _total_ss
from core.stats.guards import refuse_constant, refuse_large, refuse_no_error
from core.stats.heritability import _blups, _lrt
from core.stats.levels import natural_key
from core.stats.multcomp import ALTERNATIVES, _interval, _raw_p, s_grid
from core.stats.reml import reml_fit

_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(48)
_WEIGHTS = _WEIGHTS / np.sqrt(2 * np.pi)
_CHEB_NODES = 64  # сортов больше — P Даннетта по узлам, а не интегралом на каждый
_MIN_DF = 10  # меньше df ошибки — SED и Даннетт грубы [BioStat]


def augmented_rcbd(values: list[float], group: list[str], block: list[str],
                   column_names: dict[str, str] | None = None, control: str = "",
                   alternative: str = "two-sided", alpha: float = 0.05) -> StatResult:
    """group — сорт (стандарты и новые вместе), block — блок; control — стандарт для Даннетта."""
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative ∈ {ALTERNATIVES}")
    frame = _frame(values, group, block)
    result = StatResult(method="augmented_rcbd")
    if refuse_constant(result, frame["y"]) or refuse_large(result, len(frame)):
        return result
    checks, new = split_entries(frame)
    if not _guard(frame, checks, new, result):
        return result
    result.n = len(frame)
    fit = _fixed_fit(frame, checks, new)
    if refuse_no_error(result, frame["y"], fit["s2"] * fit["df"]):
        return result
    result.parameters.update({"alpha": alpha, "checks": checks, "n_new": len(new),
                              "genotype_name": (column_names or {}).get("group", "сорт")})
    _anova(frame, fit, result)
    _sed_kinds(fit, alpha, result)
    _dunnett(fit, _control(control, fit, result), alternative, alpha, result)
    _ranking(frame, fit, _reml(frame, fit, result), result)
    return result


# --- План -------------------------------------------------------------------------


def _frame(values, group, block) -> pd.DataFrame:
    frame = pd.DataFrame({"y": values, "g": group, "b": block})
    frame = frame[np.isfinite(frame["y"].astype(float)) & (frame["g"] != "") & (frame["b"] != "")]
    return frame.astype({"y": float}).reset_index(drop=True)


def split_entries(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Стандарты (есть во всех блоках) и новые сорта (одна делянка)."""
    n_blocks = frame["b"].nunique()
    seen, plots = frame.groupby("g")["b"].nunique(), frame.groupby("g").size()
    checks = [g for g in seen.index if n_blocks > 1 and seen[g] == n_blocks]
    new = [g for g in plots.index if plots[g] == 1 and g not in checks]
    return sorted(checks, key=natural_key), sorted(new, key=natural_key)


def _guard(frame: pd.DataFrame, checks: list[str], new: list[str], result: StatResult) -> bool:
    def refuse(code: str, text: str, **params) -> bool:
        result.add_warning(code, text, Severity.ERROR, params=params)
        return False

    if len(checks) < 2:
        return refuse("augmented_few_checks", "Нужны хотя бы два стандарта, которые есть в каждом блоке (и хотя бы "
                      "два блока): ошибка опыта оценивается только по ним")
    if not new:
        return refuse("augmented_no_new", "Нет новых сортов — вариантов ровно с одной делянкой: это обычный RCBD")
    other = sorted(set(frame["g"]) - set(checks) - set(new), key=natural_key)
    if other:
        names = ", ".join(other[:5]) + ("…" if len(other) > 5 else "")
        return refuse("augmented_partial", f"Сорта не в каждом блоке, но и не на одной делянке: {names}. Такой план "
                      "анализирует смешанная модель", names=names)
    if frame[frame["g"].isin(checks)].groupby(["g", "b"]).size().nunique() > 1:
        return refuse("augmented_unequal_checks", "У стандартов разное число делянок в блоках: такой план "
                      "анализирует смешанная модель")
    df = len(frame) - len(checks) - len(new) - frame["b"].nunique() + 1
    if df < _MIN_DF:
        result.add_warning("augmented_few_df", f"У ошибки только {df} df: она оценена лишь по стандартам, сравнения "
                           "грубы. Добавьте блоки или стандарты", Severity.INFO, params={"df": df})
    return True


# --- Фиксированный анализ ----------------------------------------------------------


def _indicators(codes: pd.Series, levels: list[str]) -> np.ndarray:
    return np.column_stack([(codes == lev).to_numpy(float) for lev in levels])


def _fixed_fit(frame: pd.DataFrame, checks: list[str], new: list[str]) -> dict:
    """МНК y = сорт + блок; средние сортов усреднены по блокам, unit_cov — их ковариация / s²."""
    levels = checks + new
    blocks = sorted(frame["b"].unique(), key=natural_key)
    x = np.column_stack([_indicators(frame["g"], levels), _indicators(frame["b"], blocks)[:, 1:]])
    y = frame["y"].to_numpy(float)
    inv = np.linalg.inv(x.T @ x)
    beta = inv @ x.T @ y
    df = len(y) - x.shape[1]
    rows = np.column_stack([np.eye(len(levels)), np.full((len(levels), len(blocks) - 1), 1 / len(blocks))])
    where = dict(zip(frame["g"], frame["b"]))
    return {"levels": levels, "checks": checks, "new": new, "blocks": blocks, "df": df,
            "s2": float(np.sum((y - x @ beta) ** 2) / df), "means": rows @ beta,
            "unit_cov": rows @ inv @ rows.T, "block_of": {g: where[g] for g in new}}


def _contrast_ss(fit: dict, rows: np.ndarray) -> tuple[float, int]:
    """SS гипотезы L·m = 0 (остальные члены модели на месте) и её df."""
    est = rows @ fit["means"]
    return float(est @ np.linalg.solve(rows @ fit["unit_cov"] @ rows.T, est)), len(rows)


def _anova(frame: pd.DataFrame, fit: dict, result: StatResult) -> None:
    """Блоки, сорта с поправкой на блоки и их три части: стандарты, новые, новые против стандартов."""
    seq = _sequential(frame, [("Blocks", [("b",)]), ("Genotypes", [("g",)])])
    c, n, denom = len(fit["checks"]), len(fit["new"]), (fit["s2"], fit["df"])
    eye = np.eye(c + n)
    parts = [("Checks", _contrast_ss(fit, eye[1:c] - eye[0]))]
    if n > 1:
        parts.append(("New entries", _contrast_ss(fit, eye[c + 1:] - eye[c])))
    versus = np.concatenate([np.full(c, -1 / c), np.full(n, 1 / n)])[None, :]
    parts.append(("New entries vs checks", _contrast_ss(fit, versus)))
    rows = [_line("Blocks", "block", *seq["Blocks"], None),
            _line("Genotypes (adjusted for blocks)", "intra", *seq["Genotypes"], denom)]
    rows += [_line(term, "within_term", ss, df, denom)
             for term, (ss, df) in parts]
    rows.append(_line("Residual", "intra", fit["s2"] * fit["df"], fit["df"], None))
    result.parameters["anova_table"] = rows
    result.statistics.update({"p_value": rows[1].get("p"), "ms_resid": fit["s2"], "df_resid": fit["df"],
                              "ss_total": _total_ss(frame)})


def _sed_unit(fit: dict, i: int, j: int) -> float:
    """SED / s разности средних сортов i и j."""
    v = fit["unit_cov"]
    return float(np.sqrt(v[i, i] + v[j, j] - 2 * v[i, j]))


def _sed_kinds(fit: dict, alpha: float, result: StatResult) -> None:
    """Четыре вида SED: зависят только от вида пары — план по стандартам полный."""
    c, block_of, levels = len(fit["checks"]), fit["block_of"], fit["levels"]
    kinds: dict[str, tuple[int, int]] = {"check_check": (0, 1), "new_check": (0, c)}
    for i, j in combinations(range(c, len(levels)), 2):
        kinds.setdefault("new_same" if block_of[levels[i]] == block_of[levels[j]] else "new_diff", (i, j))
        if len(kinds) == 4:
            break
    t_crit, s = float(stats.t.ppf(1 - alpha / 2, fit["df"])), np.sqrt(fit["s2"])
    order = ("check_check", "new_same", "new_diff", "new_check")
    seds = {k: float(s * _sed_unit(fit, *kinds[k])) for k in order if k in kinds}
    result.parameters["augmented_sed"] = [{"kind": k, "sed": v, "df": fit["df"], "lsd": t_crit * v}
                                          for k, v in seds.items()]


# --- Даннетт: новые против стандарта -----------------------------------------------


def _control(control: str, fit: dict, result: StatResult) -> int:
    """Номер стандарта для сравнений: заданный или с наибольшим средним."""
    checks = fit["checks"]
    if control.strip():
        lookup = {g.lower(): i for i, g in enumerate(checks)}
        if control.strip().lower() not in lookup:
            raise ValueError(f"Стандарт «{control}» не найден; стандарты: {', '.join(checks)}")
        return lookup[control.strip().lower()]
    best = int(np.argmax(fit["means"][:len(checks)]))
    result.add_warning("augmented_control_default", f"Новые сорта сравниваются со стандартом «{checks[best]}» — у него "
                       "наибольшее среднее; другой стандарт задаётся в параметрах", Severity.INFO,
                       params={"control": checks[best]})
    return best


def max_t_cdf(fit: dict, control: int, two_sided: bool) -> Callable[[float], float]:
    """P(max|T| ≤ q) (или max T ≤ q) для разностей «новый − стандарт».

    Разность / σ = e_i − u_j: у сортов блока j общая ошибка u_j (блок и стандарт), у разных
    блоков u коррелируют одинаково — u_j = √cov·g + √(var − cov)·h_j. При данных s, g, h
    разности независимы, поэтому интеграл трёхслойный и точный (квадратуры, без Монте-Карло).
    """
    c, v = len(fit["checks"]), fit["unit_cov"]
    sizes = Counter(Counter(fit["block_of"].values()).values())  # новых сортов в блоке → таких блоков
    var_diff = v[c, c] + v[control, control] - 2 * v[c, control]
    shared, common = var_diff - 1, _common_cov(fit, control)
    grid, s_weights = s_grid(fit["df"])
    s = grid[:, None, None]
    u = np.sqrt(common) * _NODES[None, :, None] + np.sqrt(max(shared - common, 0.0)) * _NODES[None, None, :]

    def cdf(q: float) -> float:
        half = q * s * np.sqrt(var_diff)
        p = stats.norm.cdf(half + u) - (stats.norm.cdf(-half + u) if two_sided else 0.0)
        blocks = np.prod([((p ** k) @ _WEIGHTS) ** many for k, many in sizes.items()], axis=0)
        return float(min(s_weights @ (blocks @ _WEIGHTS), 1.0))

    return cdf


def _common_cov(fit: dict, control: int) -> float:
    """Ковариация разностей двух новых сортов из разных блоков со стандартом (в единицах σ²)."""
    c, v, levels = len(fit["checks"]), fit["unit_cov"], fit["levels"]
    first = fit["block_of"][levels[c]]
    for j in range(c + 1, len(levels)):
        if fit["block_of"][levels[j]] != first:
            return float(max(v[c, j] - v[c, control] - v[j, control] + v[control, control], 0.0))
    return 0.0  # все новые в одном блоке: общая ошибка у всех одна


def _upper_tails(cdf: Callable[[float], float], stat: np.ndarray) -> np.ndarray:
    """1 − cdf(t) для каждого нового сорта; если их много — интерполяция по узлам Чебышёва (до 1e-10)."""
    low, high = float(stat.min()), float(stat.max())
    if stat.size <= _CHEB_NODES or high <= low:
        return np.array([1 - cdf(v) for v in stat])
    x = np.cos(np.pi * (np.arange(_CHEB_NODES) + 0.5) / _CHEB_NODES)
    values = np.array([1 - cdf(low + (high - low) * (v + 1) / 2) for v in x])
    coef = np.polynomial.chebyshev.chebfit(x, values, _CHEB_NODES - 1)
    return np.polynomial.chebyshev.chebval(2 * (stat - low) / (high - low) - 1, coef)


def _dunnett(fit: dict, control: int, alternative: str, alpha: float, result: StatResult) -> None:
    """Разности «новый − стандарт», одновременные ДИ и P с поправкой Даннетта."""
    c, s = len(fit["checks"]), np.sqrt(fit["s2"])
    two_sided = alternative == "two-sided"
    cdf = max_t_cdf(fit, control, two_sided)
    crit = float(optimize.brentq(lambda q: cdf(q) - (1 - alpha), 0.0, 100.0, xtol=1e-8))
    new = range(c, len(fit["levels"]))
    diffs = np.array([fit["means"][j] - fit["means"][control] for j in new], dtype=float)
    seds = np.array([s * _sed_unit(fit, control, j) for j in new], dtype=float)
    ts = diffs / seds
    tails = _upper_tails(cdf, np.abs(ts) if two_sided else ts if alternative == "greater" else -ts)
    rows = []
    for j, diff, sed, t, p in zip(new, diffs.tolist(), seds.tolist(), ts.tolist(), tails.tolist()):
        rows.append({"group1": fit["levels"][control], "group2": fit["levels"][j], "mean_diff": diff, "sed": sed,
                     "t": t, "p_unadjusted": float(_raw_p(np.array(t), fit["df"], alternative)),
                     "p_adjusted": float(min(max(p, 0.0), 1.0)), "half_width": crit * sed}
                    | _interval(diff, crit * sed, alternative))
    result.parameters.update({"comparisons": rows, "control": fit["levels"][control], "critical": crit,
                              "alternative": alternative})


# --- REML: новые сорта случайные ------------------------------------------------------


def _reml(frame: pd.DataFrame, fit: dict, result: StatResult) -> dict | None:
    """σ²g новых сортов, их BLUP (среднее новых + ĝ), PEV, H² по Каллису и LRT; None — оценить нельзя."""
    checks, new, blocks = fit["checks"], fit["new"], fit["blocks"]
    if len(new) < 3:
        result.add_warning("augmented_few_new", "Новых сортов меньше трёх: σ²g и BLUP не считаются", Severity.INFO)
        return None
    x = np.column_stack([np.ones(len(frame)), _indicators(frame["b"], blocks)[:, 1:], _indicators(frame["g"], checks)])
    z, y = _indicators(frame["g"], new), frame["y"].to_numpy(float)
    model = reml_fit(y, x, [z])
    if not model["converged"]:
        result.add_warning("reml_not_converged", "REML не сошёлся: оценки ненадёжны", Severity.WARNING)
    sg2, s2 = (float(v) for v in model["theta"])
    result.statistics.update({"sigma2_g": sg2, "sigma2_e": s2})
    if sg2 <= 0:
        result.add_warning("augmented_no_variance", "Оценка σ²g новых сортов не больше нуля: различий между ними не "
                           "видно, BLUP не считаются — ранги по скорректированным средним", Severity.WARNING)
        return None
    blup = _blups(frame[frame["g"].isin(new)], model, z, sg2, y)
    lrt = _lrt(y, x, [z], model, met=False)
    mean_new = float(model["beta"][0] + model["beta"][1:len(blocks)].sum() / len(blocks))
    result.statistics.update({"h2_cullis": 1 - blup["pev_diff"] / (2 * sg2), "lrt": lrt["statistic"],
                              "p_lrt": lrt["p"], "mean_new": mean_new})
    return {r["genotype"]: {"blup": mean_new + r["blup"], "se_pred": r["se_pred"]} for r in blup["rows"]}


def _ranking(frame: pd.DataFrame, fit: dict, blups: dict | None, result: StatResult) -> None:
    """Средние стандартов и таблица новых по убыванию BLUP (без REML — скорректированного среднего)."""
    se = np.sqrt(fit["s2"] * np.diag(fit["unit_cov"]))
    raw = frame.groupby("g")["y"].agg(["mean", "size"])
    means = [{"level": g, "mean": float(m), "se": float(e), "raw_mean": float(raw.loc[g, "mean"]),
              "n": int(raw.loc[g, "size"])} for g, m, e in zip(fit["levels"], fit["means"], se)]
    c = len(fit["checks"])
    rows = [m | {"block": fit["block_of"][m["level"]]} | (blups or {}).get(m["level"], {}) for m in means[c:]]
    rows.sort(key=lambda r: -r.get("blup", r["mean"]))
    result.parameters.update({"check_means": means[:c],
                              "new_entries": [{"rank": i, **r} for i, r in enumerate(rows, 1)]})
