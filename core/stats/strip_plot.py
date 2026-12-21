"""Полосы (strip-plot, split-block): A — горизонтальными полосами, B — вертикальными.

В каждом блоке уровни A занимают полосы в одном направлении, уровни B — в другом;
делянка — пересечение полос. Отсюда три страты и три ошибки
[предл.: Gomez & Gomez 1984]:

- полосы A: A против Ea = блок × A;
- полосы B: B против Eb = блок × B;
- пересечения: A × B против Ec = остатка.

Так же делит страты R: ``aov(y ~ A*B + Error(block/(A*B)))``; блоки без F.

SED (модель со случайными блок × A, блок × B; r блоков, a и b уровней):
два уровня A — 2Ea/(rb); два уровня B — 2Eb/(ra); A при одном B — 2[Ea + (b − 1)Ec]/(rb);
B при одном A — 2[Eb + (a − 1)Ec]/(ra); разные A и B — 2[aEa + bEb + (ab − a − b)Ec]/(rab).
Для смешанных ошибок df — по Саттертуэйту.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from core.report.schema import StatResult
from core.stats.blocking import _fill_residuals
from core.stats.designs import _line, _names, _sequential, _total_ss
from core.stats.factorial import (
    _apply_transform,
    _back_transform_table,
    _design_error,
    _frame,
    _natural_order,
    _new_result,
    _no_residual,
    _rows_to_statistics,
    _select_prediction_terms,
    _settings,
    _tables_to_estimates,
)

_NONE = "none"


def strip_plot_anova(
    values: list[float],
    factor_a: list[str],
    factor_b: list[str],
    block: list[str],
    alpha: float = 0.05,
    transform_kind: str = _NONE,
    offset: float = 0.0,
    column_names: dict[str, str] | None = None,
) -> StatResult:
    """ANOVA полос с тремя ошибками и таблицы средних с SED своих страт."""
    settings = _settings(alpha, transform_kind, offset)
    names = _names(column_names, {"fa": "factor_a:A", "fb": "factor_b:B", "block": "block:Block"})
    frame = _frame(values, {"fa": factor_a, "fb": factor_b, "block": block})
    result = _new_result("strip_plot_anova", frame, settings, factors=[names["fa"], names["fb"]])
    if not (_guard(frame, result) and _apply_transform(frame, transform_kind, offset, result)):
        return result
    errors = _fit(frame, names, result)
    if errors is not None:
        _predict(frame, names, errors, settings, result)
    return result


def _guard(frame: pd.DataFrame, result: StatResult) -> bool:
    """Полный план: в каждом блоке каждое сочетание A × B ровно раз; ≥ 2 блоков и уровней."""
    if frame["fa"].nunique() < 2 or frame["fb"].nunique() < 2:
        return _design_error(result, "factor_one_level", "У фактора меньше 2 уровней")
    if frame["block"].nunique() < 2:
        return _design_error(result, "strip_plot_blocks", "Нужно хотя бы два блока")
    cells = frame.groupby(["block", "fa", "fb"]).size()
    full = frame["block"].nunique() * frame["fa"].nunique() * frame["fb"].nunique()
    if len(cells) != full or not (cells == 1).all():
        return _design_error(result, "strip_plot_invalid",
                             "Не полный план полос: в каждом блоке каждое сочетание A × B "
                             "должно встречаться ровно один раз")
    return True


def _fit(frame: pd.DataFrame, names: dict[str, str], result: StatResult) -> dict | None:
    """Три страты: SS по разностям RSS (план сбалансирован — порядок не важен)."""
    seq = _sequential(frame, [("Block", [("block",)]), ("A", [("fa",)]), ("Ea", [("block", "fa")]),
                              ("B", [("fb",)]), ("Eb", [("block", "fb")]), ("A.B", [("fa", "fb")])])
    (ea_ss, ea_df), (eb_ss, eb_df), (ec_ss, ec_df) = seq["Ea"], seq["Eb"], seq["Residual"]
    if min(ea_df, eb_df, ec_df) < 1:
        _design_error(result, "n_too_small", "Нет остаточных df в одной из страт")
        return None
    if _no_residual(ec_ss, frame):
        _design_error(result, "no_residual_variation", "Остаточной вариации нет")
        return None
    ea, eb, ec = ea_ss / ea_df, eb_ss / eb_df, ec_ss / ec_df
    a, b = names["fa"], names["fb"]
    rows = [_line("Block", "block", *seq["Block"], None),
            _line(a, "strip_a", *seq["A"], (ea, ea_df)),
            _line("StripA residual", "strip_a", ea_ss, ea_df, None),
            _line(b, "strip_b", *seq["B"], (eb, eb_df)),
            _line("StripB residual", "strip_b", eb_ss, eb_df, None),
            _line(f"{a}.{b}", "intersection", *seq["A.B"], (ec, ec_df)),
            _line("Residual", "intersection", ec_ss, ec_df, None)]
    _rows_to_statistics(rows, _total_ss(frame), result)
    result.statistics.update({"ms_strip_a": ea, "df_strip_a": ea_df, "ms_strip_b": eb, "df_strip_b": eb_df})
    _residuals(frame, result)
    return {"Ea": (ea, ea_df), "Eb": (eb, eb_df), "Ec": (ec, ec_df)}


def _residuals(frame: pd.DataFrame, result: StatResult) -> None:
    """Остатки страты пересечений: модель с блок × A и блок × B как факторами."""
    import warnings

    import statsmodels.formula.api as smf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.ols("y ~ C(block):C(fa) + C(block):C(fb) + C(fa):C(fb)", data=frame).fit()
        _fill_residuals(fit, frame, result)


def combined(parts: list[tuple[float, tuple[float, float]]]) -> tuple[float, float]:
    """Σ cᵢ·MSᵢ и df Саттертуэйта: (Σ cᵢMSᵢ)² / Σ (cᵢMSᵢ)²/dfᵢ."""
    total = sum(c * ms for c, (ms, _) in parts)
    denom = sum((c * ms) ** 2 / df for c, (ms, df) in parts if c)
    return float(total), float(total ** 2 / denom) if denom > 0 else float("inf")


def variances(errors: dict, a: int, b: int, r: int) -> dict:
    """Дисперсии среднего и разностей и их df для каждого вида сравнения."""
    ea, eb, ec = errors["Ea"], errors["Eb"], errors["Ec"]
    same_b = combined([(1, ea), (b - 1, ec)])   # A при одном B, ×1/(rb)
    same_a = combined([(1, eb), (a - 1, ec)])   # B при одном A, ×1/(ra)
    both = combined([(a, ea), (b, eb), (a * b - a - b, ec)])  # ×1/(rab)
    return {
        "A": {"mean": (ea[0] / (r * b), ea[1]), "diff": (2 * ea[0] / (r * b), ea[1])},
        "B": {"mean": (eb[0] / (r * a), eb[1]), "diff": (2 * eb[0] / (r * a), eb[1])},
        "AB": {"mean": (both[0] / (r * a * b), both[1]),
               "same_b": (2 * same_b[0] / (r * b), same_b[1]),
               "same_a": (2 * same_a[0] / (r * a), same_a[1]),
               "diff": (2 * both[0] / (r * a * b), both[1])},
    }


def _predict(frame: pd.DataFrame, names: dict[str, str], errors: dict, settings: dict,
             result: StatResult) -> None:
    """Члены по маргинальности (как у split-plot) и таблицы средних с SED своих страт."""
    rows = {r["term"]: r for r in result.parameters["anova_table"]}
    a, b = names["fa"], names["fb"]
    p_values = {("fa",): rows[a]["p"], ("fb",): rows[b]["p"], ("fa", "fb"): rows[f"{a}.{b}"]["p"]}
    chosen = _select_prediction_terms(list(p_values), p_values, settings["alpha"])
    result.parameters["prediction_terms"] = [".".join(names[k] for k in t) for t in chosen]
    var = variances(errors, frame["fa"].nunique(), frame["fb"].nunique(), frame["block"].nunique())
    result.parameters["strip_sed"] = _sed_table(var)
    tables = [_table(frame, list(t), names, var, settings["alpha"]) for t in chosen]
    if settings["transform_kind"] != _NONE:
        for table in tables:
            _back_transform_table(table, settings["transform_kind"], settings["offset"])
    result.parameters["tables"] = tables
    _tables_to_estimates(tables, settings["transform_kind"] != _NONE, 1 - settings["alpha"], result)


def _sed_table(var: dict) -> list[dict]:
    """Сводка SED и df всех пяти видов сравнения — для таблицы под ANOVA."""
    kinds = [("A", "diff", "a"), ("B", "diff", "b"), ("AB", "same_b", "a_same_b"),
             ("AB", "same_a", "b_same_a"), ("AB", "diff", "both")]
    return [{"comparison": code, "sed": float(np.sqrt(var[term][key][0])), "df": var[term][key][1]}
            for term, key, code in kinds]


def _table(frame: pd.DataFrame, keys: list[str], names: dict[str, str], var: dict, alpha: float) -> dict:
    """Средние члена с SE и ДИ, попарные разности с SED и df своего вида сравнения."""
    kind = "AB" if len(keys) == 2 else "A" if keys == ["fa"] else "B"
    means = frame.groupby(keys)["y"].mean()
    levels = [_natural_order(frame[k]) for k in keys]
    cells = list(pd.MultiIndex.from_product(levels)) if len(keys) > 1 else levels[0]
    rows = [_mean_row(cell, keys, names, float(means.loc[cell]), var[kind]["mean"], alpha) for cell in cells]
    comps = [_comparison(rows[i], rows[j], cells[i], cells[j], kind, var[kind], alpha)
             for i, j in combinations(range(len(cells)), 2)]
    return {"term": ".".join(names[k] for k in keys), "rows": rows, "comparisons": comps,
            "se_df": var[kind]["mean"][1]}


def _mean_row(cell, keys: list[str], names: dict[str, str], mean: float, var: tuple[float, float],
              alpha: float) -> dict:
    levels = cell if isinstance(cell, tuple) else (cell,)
    se = float(np.sqrt(var[0]))
    t_crit = float(stats.t.ppf(1 - alpha / 2, var[1]))
    return {"label": " × ".join(f"{names[k]}={lv}" for k, lv in zip(keys, levels)),
            "mean": mean, "se": se, "df": var[1], "ci_lower": mean - t_crit * se, "ci_upper": mean + t_crit * se}


def _comparison(row_i: dict, row_j: dict, cell_i, cell_j, kind: str, var: dict, alpha: float) -> dict:
    """Разность средних; для сочетаний SED зависит от того, совпадает ли A или B."""
    key = "diff"
    if kind == "AB":
        key = "same_a" if cell_i[0] == cell_j[0] else "same_b" if cell_i[1] == cell_j[1] else "diff"
    v, df = var[key]
    sed = float(np.sqrt(v))
    diff = row_j["mean"] - row_i["mean"]
    t_crit = float(stats.t.ppf(1 - alpha / 2, df))
    return {"group1": row_i["label"], "group2": row_j["label"], "mean_diff": diff, "sed": sed, "df": df,
            "lsd": t_crit * sed, "t": diff / sed, "p_unadjusted": float(2 * stats.t.sf(abs(diff / sed), df)),
            "ci_lower": diff - t_crit * sed, "ci_upper": diff + t_crit * sed}
