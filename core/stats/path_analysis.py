"""Путевой анализ в один уровень: корреляция признака с откликом = прямой эффект + косвенные.

Решение от 22.12.2026. Прямые эффекты p — решение R·p = r (R — корреляции признаков между
собой, r — с откликом), то есть стандартизованные коэффициенты множественной регрессии;
косвенный эффект признака i через j — R_ij·p_j, сумма строки даёт r_i. Необъяснённая часть —
остаточный эффект √(1 − R²), R² = Σ p_i·r_i [предл.: Wright 1921; Dewey & Lu 1959].

Строки таблицы — наблюдения; если задана колонка сорта с повторами, расчёт идёт по средним
сортов: корреляция по делянкам смешивает различия сортов и ошибку опыта. ДИ и P — как у
регрессии на стандартизованных колонках (``lm(scale(y) ~ scale(x))``): P те же, что в
множественной регрессии, SD колонок считаются известными.

Коллинеарность: VIF > 10 [кн. стр. 362] и число обусловленности λ_max/λ_min матрицы R —
больше 100 умеренная, больше 1000 сильная [предл.: Montgomery & Peck 1982].
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from core.report.schema import Severity, StatResult
from core.stats.basis import least_squares
from core.stats.guards import refuse_no_residual
from core.stats.multiple_regression import _VIF_LIMIT, dependent_groups
from core.stats.pca import constant_columns

CONDITION_MODERATE, CONDITION_SEVERE = 100.0, 1000.0


def path_analysis(table: Any, y: str, group: str | None = None, variables: str = "",
                  alpha: float = 0.05) -> StatResult:
    """y — отклик, group — сорт (необязательно: расчёт по средним), variables — признаки-причины."""
    from core.stats.batch import _responses

    result = StatResult(method="path_analysis")
    if y in _responses(table, variables, set()) and variables.strip():
        raise ValueError("Отклик не может быть объясняющей переменной")
    names = _responses(table, variables, {y, group})
    if len(names) < 2:
        result.add_warning("path_few_variables", "Нужно хотя бы два признака-причины: у одного прямой эффект равен "
                           "корреляции", Severity.ERROR)
        return result
    data = _rows(table, [y, *names], group, result)
    result.n = len(data)
    result.parameters.update({"response": y, "variables": names, "alpha": alpha,
                              **({"group": group} if group else {})})
    if _guard(data, [y, *names], result):
        _fill(result, data, names, alpha)
    return result


def _rows(table: Any, names: list[str], group: str | None, result: StatResult) -> np.ndarray:
    """Полные строки; при повторах сорта — средние по сорту."""
    from core.validation.parser import is_missing

    x = np.array(table.aligned_numeric(names), dtype=float).T
    keep = ~np.isnan(x).any(axis=1)
    labels = None
    if group:
        raw = table.column_values(group)
        keep &= np.array([not is_missing(v) for v in raw])
        labels = np.array([str(v).strip() for v in raw])[keep]
    if dropped := int((~keep).sum()):
        result.add_warning("missing_dropped", f"Удалено строк с пропусками: {dropped}", Severity.INFO)
    x = x[keep]
    if labels is None or len(set(labels)) == len(labels):
        return x
    levels = list(dict.fromkeys(labels))
    result.add_warning("path_means", f"Расчёт по средним: {len(levels)} сортов из {len(x)} строк", Severity.INFO,
                       params={"g": len(levels), "n": len(x)})
    result.parameters["averaged"] = True
    return np.array([x[labels == g].mean(axis=0) for g in levels])


def _guard(data: np.ndarray, names: list[str], result: StatResult) -> bool:
    n, p = len(data), len(names) - 1
    if n < p + 3:
        result.add_warning("path_few_rows", f"Наблюдений {n} на {p} признаков: нужно хотя бы {p + 3}", Severity.ERROR,
                           params={"n": n, "p": p, "need": p + 3})
        return False
    flat = constant_columns(data, data.std(axis=0, ddof=1))
    if flat.any():
        const = ", ".join(nm for nm, f in zip(names, flat) if f)
        result.add_warning("path_constant", f"Постоянные колонки: {const}", Severity.ERROR, params={"columns": const})
        return False
    design = np.column_stack([np.ones(n), data[:, 1:]])
    if groups := dependent_groups(design, names[1:]):
        text = "; ".join(", ".join(g) for g in groups)
        result.add_warning("perfect_collinearity", f"Переменные линейно зависимы: {text}. Удали "
                           "по одной переменной из каждой группы.", Severity.ERROR, params={"groups": text})
        return False
    y = data[:, 0]
    rest = y - design @ least_squares(design, y)[0]
    return not refuse_no_residual(result, float(rest @ rest), float(((y - y.mean()) ** 2).sum()))


def _fill(result: StatResult, data: np.ndarray, names: list[str], alpha: float) -> None:
    """Прямые и косвенные эффекты, их ДИ, R², остаточный эффект и диагностика коллинеарности."""
    n, p = len(data), len(names)
    corr = np.corrcoef(data, rowvar=False)
    r, rxx = corr[0, 1:], corr[1:, 1:]
    inverse = np.linalg.inv(rxx)
    direct = inverse @ r
    r2, df = float(direct @ r), n - p - 1
    se = np.sqrt(np.diag(inverse) * (1 - r2) / df)
    t, half = direct / se, stats.t.ppf(1 - alpha / 2, df) * se
    paths = rxx * direct  # [i, j]: признак i через j; на диагонали — прямой эффект
    eigen = np.linalg.eigvalsh(rxx)
    vif, condition = np.diag(inverse), float(eigen[-1] / eigen[0])
    result.parameters.update({
        "effects": [{"variable": nm, "r": float(r[i]), "direct": float(direct[i]),
                     "indirect": float(r[i] - direct[i]), "se": float(se[i]), "t": float(t[i]),
                     "p": float(2 * stats.t.sf(abs(t[i]), df)), "ci_lower": float(direct[i] - half[i]),
                     "ci_upper": float(direct[i] + half[i]), "vif": float(vif[i])} for i, nm in enumerate(names)],
        "paths": [[float(v) for v in row] for row in paths],
        "correlations": [[float(v) for v in row] for row in rxx],
        # те же матрицы строками с именами — листы выгрузки CSV и Excel
        "decomposition": _named(paths, names), "trait_correlations": _named(rxx, names)})
    f = (r2 / p) / ((1 - r2) / df)
    result.p_value = float(stats.f.sf(f, p, df))
    result.statistics.update({"F": float(f), "df_model": p, "df_resid": df, "r_squared": r2,
                              "residual_effect": float(np.sqrt(max(1 - r2, 0.0))), "condition_number": condition})
    _notes(result, names, vif, condition)


def _named(matrix: np.ndarray, names: list[str]) -> list[dict]:
    return [{"variable": nm, **{col: float(v) for col, v in zip(names, row)}} for nm, row in zip(names, matrix)]


def _notes(result: StatResult, names: list[str], vif: np.ndarray, condition: float) -> None:
    """Коллинеарность (коэффициенты неустойчивы) и подавление (знак прямого эффекта против корреляции)."""
    high = [f"{nm} ({v:.1f})" for nm, v in zip(names, vif) if v > _VIF_LIMIT]
    if high or condition > CONDITION_MODERATE:
        level = "path_collinear_severe" if condition > CONDITION_SEVERE else "path_collinear"
        listed = ", ".join(high) or "—"
        result.add_warning(level, f"Признаки сильно коррелируют между собой: VIF > 10 — {listed}; число "
                           f"обусловленности {condition:.0f}. Прямые эффекты неустойчивы", Severity.WARNING,
                           params={"names": listed, "cn": f"{condition:.0f}"})
    flipped = [e["variable"] for e in result.parameters["effects"]
               if e["r"] * e["direct"] < 0 and e["p"] < result.parameters["alpha"]]
    if flipped:
        listed = ", ".join(flipped)
        result.add_warning("path_suppression", f"Знак прямого эффекта противоположен корреляции: {listed}. "
                           "Корреляцию создают косвенные пути", Severity.INFO, params={"names": listed})
