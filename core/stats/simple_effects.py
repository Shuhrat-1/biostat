"""Простые эффекты двухфакторного ANOVA (Witte, гл. 18.9; пакет W4).

Простой эффект — влияние одного фактора при одном уровне другого.
F_se = MS_se / MS_within (ф. 18.5), SS_se = Σ n·(ȳ_ячейки − ȳ_уровня)² (ф. 18.6 для
любых n), знаменатель — общий MS_within всего опыта с df_within = N − cr.

Считаются оба набора (A при каждом уровне B и B при каждом уровне A) без
гейтинга по значимости взаимодействия (решение владельца по гл. 16): книга
советует смотреть один набор, лучше описывающий взаимодействие (стр. 355).
Рядом с P — P по Бонферрони в пределах набора [предл.]: книга множественность
простых эффектов не корректирует.

Пары ячеек внутри каждого простого эффекта — Тьюки(–Крамер) на MS_within с
q(число ячеек, df_within) и d = разность/√MS_within (стр. 357).

С блоками и крупными делянками [предл.: Welham, гл. 7–9, 16] ошибка другая — core/stats/cell_fit.py:
остаток «блок + ячейка» в полном опыте, иначе REML с df Кенварда–Роджера у каждой проверки.
Рядом — главные эффекты: средние уровней с равными весами ячеек, F и пары Тьюки–Крамера.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from core.report.schema import Severity, StatResult
from core.stats.cell_fit import CellFit, block_error, fixed_fit, reml_cells, successive, tukey_family
from core.stats.guards import no_residual, refuse_constant, refuse_large
from core.stats.levels import natural_key


def _frame(values: list[float], columns: dict[str, list[str] | None]) -> pd.DataFrame:
    """Выровнять колонки; строки с пропуском убрать."""
    given = {k: v for k, v in columns.items() if v is not None}
    if any(len(v) != len(values) for v in given.values()):
        raise ValueError("Колонки должны быть одной длины")
    frame = pd.DataFrame({"y": pd.to_numeric(pd.Series(values), errors="coerce"),
                          **{k: pd.Series(v).astype(str).str.strip() for k, v in given.items()}})
    bad = frame.drop(columns="y").isin(["", "nan", "None"]).any(axis=1)
    return frame[~bad].dropna().reset_index(drop=True)


def _cells(frame: pd.DataFrame) -> pd.DataFrame:
    """Средние, n и SS внутри ячеек (a, b)."""
    grouped = frame.groupby(["a", "b"], sort=False)["y"]
    out = grouped.agg(mean="mean", n="size").reset_index()
    out["ss"] = grouped.apply(lambda s: float(((s - s.mean()) ** 2).sum())).to_numpy()
    return out


# Ячеек больше — ковариация средних не помещается в память, и сравнивать столько средних незачем.
_MAX_CELLS = 1000


def _simple_row(sub: pd.DataFrame, fit: CellFit, rows: np.ndarray) -> dict:
    """Один простой эффект: F и P; при общей ошибке — ещё SS_se и MS (ф. 18.5–18.6)."""
    if fit.ms is None:
        return fit.test(successive(rows))
    grand = float(np.sum(sub["mean"] * sub["n"]) / sub["n"].sum())
    ss = float(np.sum(sub["n"] * (sub["mean"] - grand) ** 2))
    df = len(sub) - 1
    f = ss / df / fit.ms
    return {"ss": ss, "df": df, "ms": ss / df, "F": f, "p": float(stats.f.sf(f, df, fit.df))}


def _pairs(fit: CellFit, rows: np.ndarray, names: list[str], alpha: float) -> tuple[list[dict], dict | None]:
    """Тьюки–Крамер для ячеек одного простого эффекта; d = разность/√MS — только при общей ошибке."""
    pairs, letters = tukey_family(fit, rows, names, alpha)
    keep = ("group1", "group2", "mean_diff", "p_adj", "ci_lower", "ci_upper", "reject") + (("df",) if fit.ms is None else ())
    return [{**{k: r[k] for k in keep}, **({"cohens_d": r["mean_diff"] / fit.ms ** 0.5} if fit.ms else {})}
            for r in pairs], letters


def _family(cells: pd.DataFrame, effect: str, at: str, names: dict[str, str],
            fit: CellFit, alpha: float) -> tuple[list[dict], list[dict], dict[int, str]]:
    """Набор простых эффектов фактора effect при каждом уровне фактора at; буквы — по номеру ячейки."""
    rows, pairs, letters, unit = [], [], {}, np.eye(len(cells))
    for level in dict.fromkeys(cells[at]):
        where = np.flatnonzero(cells[at] == level)
        sub = cells.iloc[where]
        labels = [f"{x} @ {level}" for x in sub[effect]]
        rows.append({"family": f"{names[effect]} | {names[at]}", "effect_of": names[effect],
                     "at": names[at], "level": level, **_simple_row(sub, fit, unit[where])})
        found, marks = _pairs(fit, unit[where], labels, alpha)
        pairs += [{"family": rows[-1]["family"], "level": level, **pair} for pair in found]
        letters |= {int(k): (marks or {}).get(label, "") for k, label in zip(where, labels)}
    bonf = np.minimum(np.array([r["p"] for r in rows]) * len(rows), 1.0)
    for row, p_b in zip(rows, bonf):
        row["p_bonferroni"] = float(p_b)
    return rows, pairs, letters


def _margin_rows(cells: pd.DataFrame, factor: str) -> tuple[list[str], np.ndarray]:
    """Уровни фактора и строки их средних: ячейки входят с равными весами."""
    levels = sorted(set(cells[factor]), key=natural_key)
    return levels, np.array([(cells[factor] == lev) / (cells[factor] == lev).sum() for lev in levels], dtype=float)


def _margins(cells: pd.DataFrame, names: dict[str, str], fit: CellFit, alpha: float) -> list[dict]:
    """Главные эффекты: средние уровней, F равенства и все пары с буквами."""
    out = []
    for factor in ("a", "b"):
        levels, rows = _margin_rows(cells, factor)
        pairs, letters = tukey_family(fit, rows, levels, alpha)
        means = [{"level": lev, "mean": float(m), "se": float(s), "letters": (letters or {}).get(lev, "")}
                 for lev, m, s in zip(levels, rows @ fit.means, fit.se(rows))]
        out.append({"factor": names[factor], **fit.test(successive(rows)), "means": means, "comparisons": pairs})
    return out


def _interaction(cells: pd.DataFrame, fit: CellFit) -> dict:
    """F взаимодействия: все разности разностей равны нулю. Без гейтинга — для контекста."""
    d_a, d_b = (successive((_margin_rows(cells, f)[1] > 0).astype(float)) for f in ("a", "b"))
    test = fit.test(np.array([x * y for x in d_a for y in d_b]))
    return {"F_interaction": test["F"], "df_interaction": test["df"], "ddf_interaction": test["ddf"],
            "p_interaction": test["p"]}


def _guard(frame: pd.DataFrame, cells: pd.DataFrame, result: StatResult) -> bool:
    """Нужны ≥ 2 уровня каждого фактора и все ячейки."""
    n_a, n_b = frame["a"].nunique(), frame["b"].nunique()
    if n_a < 2 or n_b < 2:
        result.add_warning("too_few_groups", "У каждого фактора нужно ≥ 2 уровня", Severity.ERROR)
        return False
    if len(cells) < n_a * n_b:
        result.add_warning("simple_empty_cell",
                           "Есть пустые ячейки A × B: простые эффекты не сравнимы между уровнями.",
                           Severity.ERROR, params={"missing": n_a * n_b - len(cells)})
        return False
    return True


def _complete_blocks(frame: pd.DataFrame, cells: pd.DataFrame) -> bool:
    """Каждое сочетание в каждом блоке ровно раз, крупных делянок нет."""
    return "block" in frame and "whole" not in frame and len(frame) == frame["block"].nunique() * len(cells) \
        and not frame.duplicated(["block", "a", "b"]).any()


def _error_of(frame: pd.DataFrame, cells: pd.DataFrame, result: StatResult) -> CellFit | None:
    """Ошибка по раскладке; None — отказ записан."""
    if not {"block", "whole"} & set(frame.columns):
        df = len(frame) - len(cells)
        if df < 1 or cells["ss"].sum() == 0:
            result.add_warning("n_too_small",
                               "Нет разброса внутри ячеек: нужно ≥ 2 разных наблюдений хотя бы в "
                               "одной ячейке (MS_within).", Severity.ERROR)
            return None
        return fixed_fit(cells, float(cells["ss"].sum()) / df, df)
    if refuse_constant(result, frame["y"]):
        return None
    if _complete_blocks(frame, cells):
        ms, df = block_error(frame)
        if df < 1 or no_residual(ms * df, float(((frame["y"] - frame["y"].mean()) ** 2).sum())):
            result.add_warning("no_residual_df", "Нет остаточных степеней свободы: ошибку оценить не по чему", Severity.ERROR)
            return None
        return fixed_fit(cells, ms, df)
    return _reml_fit(frame, cells, result)


def _reml_fit(frame: pd.DataFrame, cells: pd.DataFrame, result: StatResult) -> CellFit | None:
    if refuse_large(result, len(frame)):
        return None
    fit, components = reml_cells(frame, cells)
    if fit is None:
        result.add_warning("reml_not_converged", "REML не сошёлся: проверь структуру "
                           "(тот же член в фиксированной и случайной модели, 0 df страты).", Severity.ERROR)
        return None
    result.statistics.update({f"sigma2_{k}": v for k, v in components.items()})
    return fit


def simple_effects(
    values: list[float],
    factor_a: list[str],
    factor_b: list[str],
    block: list[str] | None = None,
    whole_plot: list[str] | None = None,
    alpha: float = 0.05,
    column_names: dict[str, str] | None = None,
) -> StatResult:
    """Простые эффекты A при каждом уровне B и B при каждом уровне A (Witte, гл. 18.9)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha ∈ (0, 1)")
    cn = column_names or {}
    names = {"a": cn.get("factor_a", "A"), "b": cn.get("factor_b", "B")}
    frame = _frame(values, {"a": factor_a, "b": factor_b, "block": block, "whole": whole_plot})
    cells = _cells(frame)
    result = StatResult(method="simple_effects", n=len(frame),
                        parameters={"alpha": alpha, "factors": [names["a"], names["b"]]})
    if not _guard(frame, cells, result) or (fit := _error_of(frame, cells, result)) is None:
        return result
    result.parameters["error"] = "reml" if fit.ms is None else "blocks" if block is not None else "within"
    _fill(cells, names, fit, alpha, result)
    return result


def _fill(cells: pd.DataFrame, names: dict[str, str], fit: CellFit, alpha: float, result: StatResult) -> None:
    """Оба набора простых эффектов, взаимодействие, главные эффекты и средние ячеек."""
    a_rows, a_pairs, a_letters = _family(cells, "a", "b", names, fit, alpha)
    b_rows, b_pairs, _ = _family(cells, "b", "a", names, fit, alpha)
    if fit.ms is not None:
        result.statistics |= {"ms_within": fit.ms, "df_within": fit.df}
    if len(cells) <= _MAX_CELLS:
        result.statistics |= _interaction(cells, fit)
        result.parameters["margins"] = _margins(cells, names, fit, alpha)
    result.parameters.update({"simple_effects": a_rows + b_rows, "comparisons": a_pairs + b_pairs,
                              "cell_means": _cell_rows(cells, names, fit, a_letters)})


def _cell_rows(cells: pd.DataFrame, names: dict[str, str], fit: CellFit, letters: dict[int, str]) -> list[dict]:
    """Средние ячеек с 95% ДИ по общей ошибке; буквы сравнивают уровни A при этом уровне B."""
    unit = np.eye(len(cells))
    half = stats.t.ppf(0.975, fit.row_dfs(unit)) * fit.se(unit)
    return [{"a": r["a"], "b": r["b"], "n": int(r["n"]), "mean": float(m), "letters": letters.get(i, ""),
             "label": f"{names['a']}={r['a']} × {names['b']}={r['b']}",
             "ci_lower": float(m - h), "ci_upper": float(m + h)}
            for i, (r, m, h) in enumerate(zip(cells.to_dict("records"), fit.means, half))]
