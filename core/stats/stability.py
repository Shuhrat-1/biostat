"""Регрессия стабильности: Финли–Уилкинсон и Эберхарт–Расселл (сорт × среда).

Индекс среды Iⱼ = ȳ.ⱼ − ȳ.. (сумма равна нулю). Для каждого сорта средние по средам
регрессируют на индекс [предл.: Finlay & Wilkinson 1963]:

    bᵢ = Σⱼ ȳᵢⱼ Iⱼ / Σⱼ Iⱼ²,  δᵢⱼ = ȳᵢⱼ − ȳᵢ. − bᵢIⱼ.

bᵢ = 1 — сорт откликается на среду как среднее; > 1 — отзывчив к хорошим условиям;
< 1 — устойчив к плохим. Эберхарт и Расселл добавляют дисперсию отклонений от линии
[предл.: Eberhart & Russell 1966]:

    S²dᵢ = Σⱼ δᵢⱼ² / (e − 2) − s²/r,

где s² — средний квадрат ошибки опыта (повторности внутри сред), r — число повторностей;
F = [Σδ²/(e − 2)] / (s²/r). Стабильный сорт: b ≈ 1 и S²d ≈ 0. Без повторностей s² нет —
отклонения и bᵢ считаются, F для S²d не строится.

ANOVA — на шкале средних ячеек, как в metan::ge_reg: сорт; среда + сорт × среда;
среда (линейно); сорт × среда (линейно) — разнородность наклонов; отклонения
(суммарно и по сортам); объединённая ошибка s²/r.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from core.report.schema import Severity, StatResult
from core.stats.guards import refuse_constant
from core.stats.met import cell_means, check_table, met_anova, met_frame


def stability_regression(values: list[float], factor_a: list[str], factor_b: list[str],
                         block: list[str] | None = None, column_names: dict[str, str] | None = None,
                         alpha: float = 0.05) -> StatResult:
    """factor_a — сорт (генотип), factor_b — среда; block — повторность внутри среды."""
    frame = met_frame(values, factor_a, factor_b, block)
    result = StatResult(method="stability_regression")
    if refuse_constant(result, frame["y"]):
        return result
    table = cell_means(frame)
    check_table(table, "Регрессии стабильности")
    error = _pooled_error(frame, block is not None, result)
    m = table.to_numpy(dtype=float)
    index = m.mean(axis=0) - m.mean()
    if float(np.sum(index ** 2)) <= 1e-12 * max(1.0, float(np.abs(m).max())) ** 2:
        result.add_warning("stab_no_index", "Среды не различаются по среднему — индекса среды нет, "
                           "наклоны не определены", Severity.ERROR)
        return result
    rows = _genotype_rows(table, index, error, alpha)
    names = column_names or {}
    result.parameters.update({
        "alpha": alpha, "genotypes": [str(g) for g in table.index], "environments": [str(e) for e in table.columns],
        "genotype_name": names.get("factor_a", "сорт"), "environment_name": names.get("factor_b", "среда"),
        "environment_index": index.tolist(), "cell_means": m.tolist(), "grand_mean": float(m.mean()),
        "stability_rows": rows, "anova_table": _anova(m, index, rows, error),
        "pooled_error": error})
    result.statistics.update(_statistics(rows, error, m.shape))
    result.n = len(frame)  # b, SE и ДИ сортов — в таблице сортов (stability_rows), не в оценках
    return result


def _pooled_error(frame: pd.DataFrame, has_block: bool, result: StatResult) -> dict | None:
    """s²/r из двухфакторного ANOVA по повторностям; без повторностей — None с заметкой."""
    counts = frame.groupby(["g", "e"]).size()
    if counts.max() == 1:
        result.add_warning("stab_no_reps", "Повторностей нет: bᵢ и отклонения от линии считаются, "
                           "а F для S²d не строится — нужна ошибка повторностей", Severity.INFO)
        return None
    anova = met_anova(frame, has_block)
    if anova is None:
        result.add_warning("stab_unequal_reps", "Число повторностей в ячейках разное: анализ по средним ячеек, "
                           "F для S²d не строится", Severity.INFO)
        return None
    res = next(r for r in anova if r["term"] == "Residual")
    r = int(counts.iloc[0])
    return {"ms": res["ms"], "df": res["df"], "r": r, "ms_mean": res["ms"] / r}


def _genotype_rows(table: pd.DataFrame, index: np.ndarray, error: dict | None, alpha: float) -> list[dict]:
    """b, SE, t (b = 1), S²d и F отклонений, R² для каждого сорта."""
    e = len(index)
    sxx = float(np.sum(index ** 2))
    rows = []
    for g, y in zip(table.index, table.to_numpy(dtype=float)):
        mean = float(y.mean())
        b = float(np.dot(y, index) / sxx)
        dev = y - mean - b * index
        ss_dev = float(np.sum(dev ** 2))
        ms_dev = ss_dev / (e - 2)
        se_b = float(np.sqrt(ms_dev / sxx))
        t_crit = float(stats.t.ppf(1 - alpha / 2, e - 2))
        t = (b - 1) / se_b if se_b > 0 else float("nan")
        ss_y = float(np.sum((y - mean) ** 2))
        row = {"genotype": str(g), "mean": mean, "b": b, "se_b": se_b, "t_b1": t,
               "p_b1": float(2 * stats.t.sf(abs(t), e - 2)) if np.isfinite(t) else None,
               "ci_lower": b - t_crit * se_b, "ci_upper": b + t_crit * se_b,
               "ss_dev": ss_dev, "ms_dev": ms_dev, "r2": 1 - ss_dev / ss_y if ss_y > 0 else None,
               "s2d": None, "F_dev": None, "p_dev": None}
        if error and error["ms_mean"] > 0:
            f = ms_dev / error["ms_mean"]
            row.update({"s2d": ms_dev - error["ms_mean"], "F_dev": f,
                        "p_dev": float(stats.f.sf(f, e - 2, error["df"]))})
        rows.append(row)
    return rows


def _line(term: str, ss: float, df: int, denom: tuple[float, float] | None) -> dict:
    row = {"term": term, "df": int(df), "ss": float(ss), "ms": float(ss / df) if df else None}
    if denom and denom[0] > 0 and df:
        f = row["ms"] / denom[0]
        row.update({"F": float(f), "p": float(stats.f.sf(f, df, denom[1]))})
    return row


def _anova(m: np.ndarray, index: np.ndarray, rows: list[dict], error: dict | None) -> list[dict]:
    """ANOVA Эберхарта–Расселла на шкале средних ячеек."""
    g, e = m.shape
    gen = m.mean(axis=1)
    sxx = float(np.sum(index ** 2))
    ss_g = e * float(np.sum((gen - m.mean()) ** 2))
    ss_ege = float(np.sum((m - gen[:, None]) ** 2))
    ss_e_lin = g * sxx
    ss_ge_lin = float(sum((np.dot(y, index)) ** 2 for y in m) / sxx) - ss_e_lin
    ss_dev = float(sum(r["ss_dev"] for r in rows))
    dev = (ss_dev / (g * (e - 2)), g * (e - 2))
    err = (error["ms_mean"], error["df"]) if error else None
    out = [_line("Genotype", ss_g, g - 1, dev),
           _line("Environment + G×E", ss_ege, g * (e - 1), None),
           _line("Environment (linear)", ss_e_lin, 1, None),
           _line("G×E (linear)", ss_ge_lin, g - 1, dev),
           _line("Pooled deviation", ss_dev, g * (e - 2), err)]
    out += [_line(f"Deviation: {r['genotype']}", r["ss_dev"], e - 2, err) for r in rows]
    if error:
        out.append({"term": "Pooled error", "df": int(error["df"]), "ss": None, "ms": float(error["ms_mean"])})
    out.append({"term": "Total", "df": g * e - 1, "ss": float(np.sum((m - m.mean()) ** 2)), "ms": None})
    return out


def _statistics(rows: list[dict], error: dict | None, shape: tuple[int, int]) -> dict:
    out = {"n_genotypes": shape[0], "n_environments": shape[1],
           "b_min": min(r["b"] for r in rows), "b_max": max(r["b"] for r in rows)}
    if error:
        out.update({"ms_error": error["ms"], "df_error": error["df"], "replicates": error["r"]})
    return out
