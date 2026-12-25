"""Данные графиков-итогов: средние с ДИ, взаимодействие, ДИ разностей.

Пакет 1 плана графиков (claude/plots-plan.md). Всё берётся из уже
посчитанного результата метода (``StatResult.to_dict()``), без пересчёта:
мост вызывает :func:`summary_plots` после основного расчёта.

Соглашения ядра: разность пары — ``group2 − group1``; при трансформации
отклика таблицы средних несут ``back_*`` — значения на исходной шкале
(ДИ асимметричен, гл. 6).
"""

from __future__ import annotations

import math
import re

from core.numtext import plain_number
from datetime import date
from typing import Any

from scipy import stats

MAX_PAIRS = 30   # больше пар — forest нечитаем, остаётся таблица
MAX_LEVELS = 20  # уровней на оси средних
MAX_LINES = 10   # линий на графике взаимодействия

_CELL = re.compile(r"^\s*([^=]+?)=(.*)$")


def _ok(*values: Any) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def _transformed(params: dict[str, Any]) -> bool:
    return params.get("transform") not in (None, "", "none")


_SCALES = {"log10": "log₁₀({})", "ln": "ln({})", "sqrt": "√({})", "logit": "logit({})", "logit_pct": "logit({} %)"}
# Методы, чьи средние остаются на шкале анализа: обратно их переводят только таблицы моделей.
_ANALYSIS_MEANS = {"mean_comparisons", "polynomial_contrasts", "bibd_anova", "ancova", "mixed_model"}


def scale_name(params: dict[str, Any], name: str, key: str = "transform", offset: str = "offset") -> str | None:
    """Подпись оси на шкале анализа: «ln(урожай + 1)»; None — отклик не преобразован."""
    if params.get(key) not in _SCALES:
        return None
    c = params.get(offset)
    return _SCALES[params[key]].format(f"{name} + {c:g}" if _ok(c) and c else name)


def _mark_scale(method: str, params: dict, out: dict[str, Any]) -> None:
    """Отметить графики на шкале анализа: без этого log10 отклика подписан как сам отклик."""
    if not _transformed(params):
        return
    if method in _ANALYSIS_MEANS and out.get("means_ci"):
        out["means_ci"] = {**out["means_ci"], "analysis_scale": True}
    if (out.get("differences") or {}).get("kind") == "diff":
        out["differences"] = {**out["differences"], "analysis_scale": True}


def _mean_item(row: dict, label: str, back: bool) -> dict | None:
    """Строка таблицы средних → точка с ДИ (исходная шкала, если есть)."""
    if row.get("estimable") is False:
        return None
    keys = ("back_mean", "back_ci_lower", "back_ci_upper") if back else \
        ("mean", "ci_lower", "ci_upper")
    mean, lo, hi = (row.get(k) for k in keys)
    if not _ok(mean, lo, hi):
        return None
    return {"label": label, "mean": mean, "lower": lo, "upper": hi}


def means_from_rows(rows: list[dict], back: bool, label_key: str = "label",
                    interval: str = "ci") -> dict | None:
    """Средние с ДИ для оси категорий; None — нечего или слишком много."""
    items = [it for r in rows if (it := _mean_item(r, str(r.get(label_key)), back))]
    if not items or len(items) > MAX_LEVELS:
        return None
    return {"items": items, "interval": interval, "numeric": False}


def _cell(label: str) -> list[tuple[str, str]] | None:
    """«A=a × B=b» → [(A, a), (B, b)]."""
    parts = [_CELL.match(p) for p in label.split("×")]
    if not all(parts):
        return None
    return [(m.group(1).strip(), m.group(2).strip()) for m in parts]


def interaction_from_rows(rows: list[dict], back: bool) -> dict | None:
    """График взаимодействия двух факторов по таблице средних ячеек."""
    cells = [(_cell(str(r.get("label", ""))), _mean_item(r, "", back)) for r in rows]
    if not cells or any(c is None or len(c) != 2 for c, _ in cells):
        return None
    (fa, _), (fb, _) = cells[0][0]
    levels_a = list(dict.fromkeys(c[0][1] for c, _ in cells))
    levels_b = list(dict.fromkeys(c[1][1] for c, _ in cells))
    if len(levels_b) > MAX_LINES or len(levels_a) > MAX_LEVELS:
        return None
    grid = {(c[0][1], c[1][1]): it for c, it in cells}
    series = []
    for b in levels_b:
        pts = [grid.get((a, b)) for a in levels_a]
        series.append({"name": b, "values": [p["mean"] if p else None for p in pts],
                       "lower": [p["lower"] if p else None for p in pts],
                       "upper": [p["upper"] if p else None for p in pts]})
    return {"factor_a": fa, "factor_b": fb, "levels_a": levels_a, "series": series}


def differences_from(comparisons: list[dict]) -> dict | None:
    """ДИ разностей пар group2 − group1 (forest); опорная линия 0."""
    items = []
    for c in comparisons:
        diff = c.get("mean_diff")
        lo, hi = c.get("ci_lower"), c.get("ci_upper")
        if not _ok(lo, hi) and _ok(diff, c.get("half_width")):
            lo, hi = diff - c["half_width"], diff + c["half_width"]
        if _ok(diff, lo, hi):
            items.append({"label": f"{c['group2']} − {c['group1']}", "diff": diff,
                          "lower": lo, "upper": hi})
    if not items or len(items) > MAX_PAIRS:
        return None
    return {"items": items, "reference": 0.0, "kind": "diff"}


def rank_differences(comparisons: list[dict]) -> dict | None:
    """Тест Данна: разности средних рангов group2 − group1 с интервалами Бонферрони."""
    items = [{"label": f"{c['group2']} − {c['group1']}", "diff": c["rank_diff"],
              "lower": c["rank_ci_lower"], "upper": c["rank_ci_upper"]}
             for c in comparisons if _ok(c.get("rank_diff"), c.get("rank_ci_lower"), c.get("rank_ci_upper"))]
    if not items or len(items) > MAX_PAIRS:
        return None
    return {"items": items, "reference": 0.0, "kind": "diff", "axis": "axis.rankDiff"}


def two_group_difference(result: dict, labels: list[str]) -> dict | None:
    """Разность двух групп с ДИ: t — средних, Манна–Уитни — сдвиг Ходжеса–Лемана.

    Ядро считает первая − вторая (a − b); подпись и знак — как у пар: вторая − первая.
    """
    st = result.get("statistics", {})
    keys = (("hl_shift", "hl_ci_lower", "hl_ci_upper") if result.get("method") == "mann_whitney"
            else ("mean_diff", "ci_lower", "ci_upper"))
    diff, lo, hi = (st.get(k) for k in keys)
    if len(labels) != 2 or not _ok(diff, lo, hi):
        return None
    center = "median" if result.get("method") == "mann_whitney" else "mean"
    return {"items": [{"label": f"{labels[1]} − {labels[0]}", "diff": -diff, "lower": -hi,
                       "upper": -lo}], "reference": 0.0, "kind": "diff", "title": "two",
            "center": center}


def _contrasts(params: dict) -> dict | None:
    """Оценки контрастов с ДИ (гл. 4.5); опорная линия 0."""
    items = [{"label": str(c["term"]), "diff": c["estimate"], "lower": c["ci_lower"],
              "upper": c["ci_upper"]} for c in params.get("contrasts") or []
             if _ok(c.get("estimate"), c.get("ci_lower"), c.get("ci_upper"))]
    if not items or len(items) > MAX_PAIRS:
        return None
    return {"items": items, "reference": 0.0, "kind": "diff", "title": "contrasts"}


def _ratios(ratios: list[dict]) -> dict | None:
    """Отношения средних на исходной шкале после log (гл. 6); опорная 1."""
    items = [{"label": f"{r['group2']} / {r['group1']}", "diff": r["ratio"],
              "lower": r["ci_lower"], "upper": r["ci_upper"]}
             for r in ratios if _ok(r.get("ratio"), r.get("ci_lower"), r.get("ci_upper"))]
    if not items or len(items) > MAX_PAIRS:
        return None
    return {"items": items, "reference": 1.0, "kind": "ratio"}


def _equivalence(params: dict) -> dict | None:
    """TOST: разности с контролем, ДИ и границы ±c (гл. 10.5)."""
    margin = params.get("margin")
    if params.get("margin_kind") == "percent" and _ok(margin, params.get("control_mean")):
        margin = margin / 100 * params["control_mean"]
    control = params.get("control", "")
    items = [{"label": f"{r['level']} − {control}", "diff": r["difference"],
              "lower": r["ci_lower"], "upper": r["ci_upper"]}
             for r in params.get("equivalence", [])
             if _ok(r.get("difference"), r.get("ci_lower"), r.get("ci_upper"))]
    if not items or len(items) > MAX_PAIRS or not _ok(margin):
        return None
    return {"items": items, "reference": 0.0, "kind": "diff", "margin": abs(margin)}


def _numeric_levels(means: dict) -> dict:
    """Уровни-дозы (полиномиальный контраст): ось x числовая."""
    values = [plain_number(it["label"]) for it in means["items"]]
    if None in values:
        return means
    for it, value in zip(means["items"], values):
        it["x"] = value
    return {**means, "numeric": True}


def _labelled_means(result: dict) -> dict | None:
    """Средние с ДИ из оценок mean_<вариант> (блочные методы), как есть — на исходной шкале."""
    est = {e["name"]: e for e in result.get("estimates", [])}
    rows = [{"label": lab, "mean": est[f"mean_{lab}"].get("value"),
             "ci_lower": est[f"mean_{lab}"].get("ci_lower"),
             "ci_upper": est[f"mean_{lab}"].get("ci_upper")}
            for lab in result["parameters"].get("labels", []) if f"mean_{lab}" in est]
    return means_from_rows(rows, back=False)


def _adjusted_means(params: dict) -> dict | None:
    """Скорректированные средние ANCOVA: ± SE (df в результате нет)."""
    rows = [{"label": r["group"], "mean": r["mean"],
             "ci_lower": r["mean"] - r["se"], "ci_upper": r["mean"] + r["se"]}
            for r in params.get("adjusted_means", []) if _ok(r.get("mean"), r.get("se"))]
    return means_from_rows(rows, back=False, interval="se")


def _bibd_means(params: dict) -> dict | None:
    """Скорректированные средние BIBD точками: их сравнивают по одному SED (НСР
    рядом); ДИ отдельного скорректированного среднего метод не даёт."""
    adjusted = params.get("adjusted_means") or {}
    rows = [{"label": str(k), "mean": v, "ci_lower": v, "ci_upper": v}
            for k, v in adjusted.items() if _ok(v)]
    return means_from_rows(rows, back=False, interval="none")


def lsd_of(source: dict, params: dict) -> dict | None:
    """НСР (LSD) для планки на графике средних: один SED на все пары, шкала анализа.
    На трансформированной шкале планка к средним исходной шкалы не прикладывается."""
    value = source.get("lsd")
    if not _ok(value) or _transformed(params):
        return None
    alpha = params.get("alpha", 0.05)
    return {"value": float(value), "alpha": float(alpha) if _ok(alpha) else 0.05}


def _model_tables(params: dict) -> dict[str, Any]:
    """Таблицы средних модели: взаимодействие (2 фактора) и средние с ДИ."""
    out: dict[str, Any] = {}
    back = _transformed(params)
    for table in params.get("tables", []):
        rows = table.get("rows", [])
        if "interaction" not in out and (inter := interaction_from_rows(rows, back)):
            out["interaction"] = inter
            continue  # те же ячейки средними с ДИ не дублируем
        if "means_ci" not in out and (means := means_from_rows(rows, back)):
            out["means_ci"] = {**means, "term": table.get("term", "")}
            if lsd := lsd_of(table, params):
                out["means_ci"]["lsd"] = lsd
    return out


_COMPARISONS = {"alpha_lattice_anova", "augmented_rcbd", "tukey_hsd", "scheffe_test", "welch_anova", "treatment_means", "rcbd_anova",
                "rcbd_subsampling_anova", "bibd_anova", "mean_comparisons", "rm_anova",
                "simple_effects", "two_proportions", "mcnemar_test"}
_BLOCKED = {"rcbd_anova", "rcbd_subsampling_anova"}
_TABLES = {"factorial_anova", "latin_square_anova", "nested_anova", "unbalanced_anova",
           "split_plot_anova", "strip_plot_anova"}


# --- Пакет 2: кривые по группам и графики против x -------------------------------------

def _pairs(xs: list, ys: list) -> list[list[float]]:
    return [[x, y] for x, y in zip(xs, ys) if _ok(x, y)]


def _curve(name: str, cv: dict) -> dict:
    """Кривая группы на сетке x; полоса ДИ — если есть и конечна везде."""
    out = {"name": name, "line": _pairs(cv["x"], cv["fitted"])}
    lo, hi = cv.get("lower"), cv.get("upper")
    if lo and hi and all(_ok(v) for v in list(lo) + list(hi)):
        out["band"] = {"lower": _pairs(cv["x"], lo), "upper": _pairs(cv["x"], hi)}
    return out


def _block_curves(params: dict) -> dict | None:
    """Кривые всех групп (curve_in_blocks, nonlinear_in_blocks), гл. 17 + 15.3."""
    curves = params.get("curves", [])
    pts = params.get("points")
    if len(curves) < 2 or not pts or len(curves) > MAX_LINES:
        return None
    return {"points": [[x, y, None] for x, y in _pairs(pts["x"], pts["y"])],
            "curves": [_curve(str(c.get("group")), c) for c in curves]}


def _group_lines(params: dict) -> dict | None:
    """Данные и линии итоговой модели: регрессия с группами и ANCOVA (гл. 15)."""
    gl = (params.get("plots") or {}).get("covariate_lines") or params.get("group_lines")
    if not gl or len(gl["lines"]) > MAX_LINES:
        return None
    points = [[x, y, g] for x, y, g in zip(gl["x"], gl["y"], gl["group"]) if _ok(x, y)]
    return {"points": points,
            "curves": [{"name": ln["group"], "line": _pairs(ln["x"], ln["fitted"])}
                       for ln in gl["lines"]]}


_CRITERIA = {"adj_r_squared": "R²adj", "aic": "AIC", "sbc": "SBC"}


def _mark_best_models(curves: dict, best: dict) -> dict:
    """Сравнение кривых (Table 17.12): к имени лучшей модели — критерии, по
    которым она лучшая; заголовок — «модели», а не «группы»."""
    renamed = []
    for cv in curves["curves"]:
        wins = [label for key, label in _CRITERIA.items() if best.get(key) == cv["name"]]
        renamed.append({**cv, "name": f"{cv['name']} ({', '.join(wins)})" if wins else cv["name"]})
    return {**curves, "curves": renamed, "title": "models"}


def _extra_scatters(params: dict) -> list[dict]:
    """Графики против x и индексные: остатки, |остатки|, расхождения CV, рычаги, Кук."""
    plots, thr = params.get("plots") or {}, params.get("thresholds") or {}
    names = params.get("variables") or ["x1", "x2"]
    out = []

    def add(kind: str, xs: list, ys: list, ref: list[float], x_name: str = "") -> None:
        if points := _pairs(xs, ys):
            out.append({"kind": kind, "points": points, "ref": ref, "x_name": x_name})

    if rx := plots.get("residual_vs_x"):
        add("residual_vs_x", rx["x"], rx["residuals"], [0.0])
    # Поверхность отклика: x — список значений, остатки — std_residuals (порядок строк).
    for i, key in enumerate(("residual_vs_x1", "residual_vs_x2")):
        if isinstance(xs := plots.get(key), list) and plots.get("std_residuals"):
            add("residual_vs_x", xs, plots["std_residuals"], [0.0],
                str(names[i]) if i < len(names) else "")
    if ov := plots.get("observed_vs_fitted"):
        add("observed_vs_fitted", ov["fitted"], ov["observed"], [])
    if dv := plots.get("discrepancy_vs_x"):
        add("discrepancy_vs_x", dv["x"], dv["discrepancy"], [0.0])
    if ar := plots.get("abs_residual_vs_fitted"):
        add("abs_residual_vs_fitted", ar["fitted"], ar["abs_residuals"], [])
    if lv := plots.get("leverage_vs_x"):
        add("leverage_vs_x", lv["x"], lv["leverage"], [thr["leverage"]] if _ok(thr.get("leverage")) else [])
    if ck := plots.get("cook_vs_fitted"):
        ref = [thr["modified_cook"]] if _ok(thr.get("modified_cook")) else []
        add("cook_vs_fitted", ck["fitted"], ck["cook"], ref)
    return out


# --- Множественная регрессия: коэффициенты, частные остатки, VIF ---------------------

MAX_PARTIAL = 8  # графиков частных остатков (по одному на переменную)


def _regression_parts(result: dict) -> dict[str, Any]:
    """График коэффициентов (стандартизованные β с ДИ: b·sd(x)/sd(y) —
    сравнимы при разных единицах), частные остатки ê + b·x против x
    (Welham 14.6; изгиб loess — нелинейность по этой переменной) и VIF."""
    params = result.get("parameters", {})
    plots = params.get("plots") or {}
    partial = plots.get("partial_residuals") or {}
    observed = (plots.get("observed_vs_fitted") or {}).get("observed") or []
    out: dict[str, Any] = {}
    y = [v for v in observed if _ok(v)]
    sd_y = statistics_sd(y)
    items = []
    for row in params.get("parameter_tests") or []:
        part = partial.get(row.get("term"))
        if not part or not sd_y or not _ok(row.get("estimate"), row.get("ci_lower"), row.get("ci_upper")):
            continue
        k = statistics_sd([v for v in part["x"] if _ok(v)]) / sd_y
        items.append({"label": str(row["term"]), "diff": row["estimate"] * k,
                      "lower": row["ci_lower"] * k, "upper": row["ci_upper"] * k})
    if items:
        out["coefficients"] = {"items": items, "reference": 0.0, "kind": "diff"}
    panels = []
    for name, part in list(partial.items())[:MAX_PARTIAL]:
        if points := _pairs(part["x"], part["partial"]):
            panels.append({"name": str(name), "points": points, "slope": part["slope"],
                           "smooth": _smooth(points)})
    if panels:
        out["partial_residuals"] = panels
    vif = [{"name": str(v["variable"]), "vif": v["vif"]} for v in params.get("vif") or [] if _ok(v.get("vif"))]
    if vif:
        out["vif"] = vif
    return out


def statistics_sd(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


def _smooth(points: list[list[float]]) -> list[list[float]] | None:
    from core.stats.plotdata import residual_smooth
    return residual_smooth([p[0] for p in points], [p[1] for p in points])


# --- Пакет 3: GLM, порядковые и категориальные данные, парные измерения --------------

MAX_PAIR_LINES = 60  # больше объектов — линии до/после сливаются, остаётся гистограмма


def _glm_predictions(params: dict) -> dict | None:
    """Предсказания по уровням первого фактора на натуральной шкале (гл. 18):
    обратное связующее преобразование, ДИ асимметричен."""
    preds = params.get("factor_predictions") or []
    if not preds:
        return None
    factor = preds[0]["factor"]
    rows = [{"label": p["level"], "mean": p.get("natural"), "ci_lower": p.get("natural_lower"),
             "ci_upper": p.get("natural_upper")} for p in preds if p["factor"] == factor]
    if any(r["ci_lower"] is not None for r in rows):  # уровень у предела (0 или 100 %) — точка без ДИ
        rows = [r if r["ci_lower"] is not None else {**r, "ci_lower": r["mean"], "ci_upper": r["mean"]} for r in rows]
    means = means_from_rows(rows, back=False)
    if means is None:
        # ДИ не посчитаны (вырожденная ковариация, напр. ZINB) — только точки.
        rows = [{**r, "ci_lower": r["mean"], "ci_upper": r["mean"]} for r in rows]
        means = means_from_rows(rows, back=False, interval="none")
    return {**means, "term": factor, "title": "predictions"} if means else None


def _category_probabilities(params: dict) -> dict | None:
    """Вероятности категорий порядкового отклика по уровням (составные столбцы)."""
    cats = params.get("categories") or []
    probs = params.get("category_probabilities") or []
    if not cats or not probs or len(probs) > MAX_LEVELS:
        return None
    several = len({p["factor"] for p in probs}) > 1
    rows = [{"label": f"{p['factor']}={p['level']}" if several else str(p["level"]),
             "values": [p["probabilities"].get(c) for c in cats]} for p in probs]
    if not all(_ok(*r["values"]) for r in rows):
        return None
    return {"categories": [str(c) for c in cats], "rows": rows}


def _contingency(params: dict) -> dict | None:
    """Теплокарта таблицы сопряжённости: цвет — скорректированный остаток,
    подпись — наблюдённая частота (|остаток| > 2 — ячейка выделяется), гл. 18.6."""
    table, cells = params.get("table") or {}, params.get("cells") or []
    rows, cols = table.get("rows") or [], table.get("columns") or []
    if not cells or len(rows) > MAX_LEVELS or len(cols) > MAX_LEVELS:
        return None
    ri = {str(r): i for i, r in enumerate(rows)}
    ci = {str(c): i for i, c in enumerate(cols)}
    data = [[ci[str(c["column"])], ri[str(c["row"])], c["adjusted_residual"], c["observed"],
             c["expected"]] for c in cells
            if _ok(c.get("adjusted_residual"), c.get("observed"), c.get("expected"))]
    return {"rows": [str(r) for r in rows], "columns": [str(c) for c in cols],
            "cells": data} if data else None


def paired_plot(before: list[float], after: list[float], names: tuple[str, str]) -> dict:
    """До/после по объектам и гистограмма разностей до − после (как в ядре)."""
    from core.stats.plotdata import histogram_data

    pairs = [[b, a] for b, a in zip(before, after) if _ok(b, a)]
    diffs = [b - a for b, a in pairs]
    return {"labels": list(names), "pairs": pairs if len(pairs) <= MAX_PAIR_LINES else None,
            "diff_hist": histogram_data(diffs)}


# --- Пакет 4: планирование и отбор моделей, поверхность отклика ---------------------------

MAX_SUBSETS = 500  # точек на графике Cp / R²adj


def _power_curve(params: dict) -> dict | None:
    """Мощность против повторности n и целевая мощность (гл. 10)."""
    rows = params.get("replication_table") or []
    points = _pairs([r.get("n") for r in rows], [r.get("power") for r in rows])
    if len(points) < 2:
        return None
    target = params.get("target_power")
    return {"kind": "power_vs_n", "points": points, "ref": [target] if _ok(target) else [],
            "x_name": "", "line": True}


def _split_power_curves(params: dict) -> dict | None:
    """Split-plot: мощность четырёх сравнений против m и целевая мощность (Example 10.2)."""
    rows = params.get("split_plot_table") or []
    series = [{"name": key, "points": _pairs([r.get("m") for r in rows],
                                             [r.get(f"{key}_power") for r in rows])}
              for key in ("a_in_b", "a", "b", "b_in_a")]
    if any(len(s["points"]) < 2 for s in series):
        return None
    target = params.get("target_power")
    return {"kind": "power_vs_n", "points": series[0]["points"], "series": series,
            "ref": [target] if _ok(target) else [], "x_name": "", "line": True}


def _subset_scatters(params: dict) -> list[dict]:
    """Все подмножества: Cp (с линией Cp = p) и R²adj против числа параметров p."""
    subsets = (params.get("subsets") or [])[:MAX_SUBSETS]
    labels = [", ".join(s.get("terms", [])) for s in subsets]
    p = [s.get("p") for s in subsets]
    out = []
    for kind, key, diagonal in (("cp_vs_p", "cp", True), ("adj_r2_vs_p", "adj_r_squared", False)):
        ys = [s.get(key) for s in subsets]
        keep = [i for i in range(len(subsets)) if _ok(p[i], ys[i])]
        if keep:
            out.append({"kind": kind, "points": [[p[i], ys[i]] for i in keep], "ref": [],
                        "x_name": "", "diagonal": diagonal, "labels": [labels[i] for i in keep]})
    return out


def _cv_models(params: dict) -> dict | None:
    """MSEP моделей при кросс-валидации (гл. 14.4); лучшая — отмечена."""
    models = params.get("models") or []
    best = ", ".join(params.get("best") or [])
    items = [{"label": ", ".join(m.get("terms", [])) or "—", "value": m["msep"]}
             for m in models if _ok(m.get("msep"))]
    if not items or len(items) > MAX_PAIRS:
        return None
    return {"kind": "msep", "items": items, "best": best}


def _step_path(params: dict) -> dict | None:
    """Путь пошагового отбора (гл. 14.3): AIC после шага (критерий AIC) или F шага."""
    steps = params.get("steps") or []
    aic = params.get("criterion") == "AIC"
    key = "aic" if aic else "F"
    items = [{"label": ("+ " if s.get("action") == "add" else "− ") + str(s.get("variable")),
              "value": s[key]} for s in steps if _ok(s.get(key))]
    if not items or len(items) > MAX_PAIRS:
        return None
    return {"kind": "steps_aic" if aic else "steps_f", "items": items, "best": ""}


def _scheme_power(params: dict) -> dict | None:
    """Мощность схем вложенной выборки (гл. 9): «блоки × образцы (всего измерений)»."""
    items = []
    for sc in params.get("schemes") or []:
        sub = "×".join(str(v) for v in sc.get("subsamples") or [])
        label = f"{sc.get('n_blocks')} × {sub} ({sc.get('measurements')})" if sub else \
            f"{sc.get('n_blocks')} ({sc.get('measurements')})"
        if _ok(sc.get("power")):
            items.append({"label": label, "value": sc["power"]})
    if not items or len(items) > MAX_PAIRS:
        return None
    return {"kind": "power", "items": items, "best": ""}


def _surface(params: dict) -> dict | None:
    """Поверхность отклика на сетке x1 × x2 (гл. 16.3); прочие x — на средних."""
    sf = params.get("surface") or {}
    x1, x2, z = sf.get("x1") or [], sf.get("x2") or [], sf.get("fitted") or []
    if not x1 or not x2 or len(z) != len(x1) or not all(len(row) == len(x2) for row in z):
        return None
    cells = [[i, j, z[i][j]] for i in range(len(x1)) for j in range(len(x2)) if _ok(z[i][j])]
    names = params.get("variables") or ["x1", "x2"]
    return {"x1": x1, "x2": x2, "cells": cells, "names": [str(n) for n in names[:2]]}


def _comparison_plots(method: str, result: dict) -> dict[str, Any]:
    """Пакет 1: средние, взаимодействие, разности."""
    params = result.get("parameters", {})
    out: dict[str, Any] = {}
    if method in _COMPARISONS and (diff := differences_from(params.get("comparisons", []))):
        out["differences"] = diff
    if method == "kruskal_wallis" and (diff := rank_differences(params.get("comparisons", []))):
        out["differences"] = diff
    if method in _TABLES:
        out.update(_model_tables(params))
    if method in ("mean_comparisons", "polynomial_contrasts", "alpha_lattice_anova"):
        means = means_from_rows(params.get("means", []), back=False, label_key="level")
        if means:
            out["means_ci"] = _numeric_levels(means) if method == "polynomial_contrasts" else means
    if method == "transformed_means":
        # Средние и асимметричные ДИ — из таблицы результата (исходная шкала), а не
        # арифметические средние ± SE по исходным значениям (аудит 02-07).
        if means := _labelled_means(result):
            out["means_ci"] = means
        if ratios := _ratios(params.get("ratios", [])):
            out["differences"] = ratios
    if method in _BLOCKED:
        # Средние вариантов с ДИ (стр. 140–141); на трансформированной шкале — ДИ
        # асимметричный на исходной, для log — отношения вместо разностей (гл. 6.3–6.4).
        if means := _labelled_means(result):
            out["means_ci"] = means
        if _transformed(params) and (ratios := _ratios(params.get("ratios", []))):
            out["differences"] = ratios
    if method == "bibd_anova" and (means := _bibd_means(params)):
        out["means_ci"] = means
    if method == "ancova" and (means := _adjusted_means(params)):
        out["means_ci"] = means
    if method == "equivalence_test" and (eq := _equivalence(params)):
        out["differences"] = eq
    if method == "simple_effects" and (inter := interaction_from_rows(
            params.get("cell_means", []), back=False)):
        out["interaction"] = inter
    if method == "chi2_goodness_of_fit" and (shares := _gof_shares(params)):
        out["means_ci"] = shares
    if method == "one_proportion" and (share := _one_share(result)):
        out["means_ci"] = share
    if method == "friedman" and (diff := differences_from(
            [{**c, "mean_diff": c.get("hl_shift")} for c in params.get("comparisons", [])])):
        out["differences"] = diff  # сдвиг Ходжеса–Лемана с ДИ, не разность средних
    if method == "treatment_contrasts" and (contrasts := _contrasts(params)):
        out["differences"] = contrasts
    if method == "two_proportions" and (shares := means_from_rows(
            params.get("proportions", []), back=False)):
        out["means_ci"] = shares
    return out


def _one_share(result: dict) -> dict | None:
    """Доля «успехов» с ДИ Уилсона (одна точка)."""
    st, params = result.get("statistics", {}), result.get("parameters", {})
    row = {"label": params.get("success", ""), "mean": st.get("proportion"),
           "ci_lower": st.get("ci_lower"), "ci_upper": st.get("ci_upper")}
    return means_from_rows([row], back=False)


def _gof_shares(params: dict) -> dict | None:
    """Наблюдаемые доли категорий с ДИ Уилсона (χ² согласия, Witte гл. 19)."""
    rows = [{"label": c["category"], "mean": c.get("p_observed"), "ci_lower": c.get("ci_lower"),
             "ci_upper": c.get("ci_upper")} for c in params.get("cells", [])]
    return means_from_rows(rows, back=False)


def _model_plots(method: str, result: dict) -> dict[str, Any]:
    """Пакеты 2–4: кривые, графики против x, GLM, категории, отбор, поверхность."""
    params = result.get("parameters", {})
    out: dict[str, Any] = {}
    if curves := _block_curves(params) or _group_lines(params):
        if method == "curve_comparison":
            curves = _mark_best_models(curves, params.get("best") or {})
        out.update({"group_curves": curves, "scatter": None})
    extra = _extra_scatters(params) + _subset_scatters(params)
    if method in ("replication_power", "replication_plan") and (power := _power_curve(params)):
        extra.append(power)
    if method == "split_plot_plan" and (power := _split_power_curves(params)):
        extra.append(power)
    if extra:
        out["extra_scatter"] = extra
    if method in ("glm_analysis", "glmm_analysis", "count_regression", "beta_regression") and \
            (pred := _glm_predictions(params)):
        out["means_ci"] = pred
    if method == "glm_analysis" and (prof := params.get("tweedie_profile")):
        out["tweedie_profile"] = {"points": prof["points"], "p_hat": prof["p_hat"],
                                  "ci": [prof["ci_lower"], prof["ci_upper"]], "cut": prof["cut"]}
    if method == "ordinal_regression" and (stack := _category_probabilities(params)):
        out["stacked"] = stack
    if method == "contingency_test" and (heat := _contingency(params)):
        out["heatmap"] = heat
    if method == "model_cross_validation" and (bars := _cv_models(params)):
        out["bars"] = bars
    if method == "stepwise_selection" and (path := _step_path(params)):
        out["bars"] = path
    if method == "sampling_scheme_power" and (power := _scheme_power(params)):
        out["bars"] = power
    if method == "response_surface" and (surface := _surface(params)):
        out["surface"] = surface
    return out


# --- Witte: профили повторных измерений, наблюдаемые/ожидаемые, таблица частот --------

def _profiles(params: dict) -> dict | None:
    """Профили субъектов по условиям (rm_anova, Witte гл. 17): линия на субъект,
    поверх — средние условий. Больше 60 субъектов — только средние."""
    pr = params.get("profiles") or {}
    conds, values = pr.get("conditions") or [], pr.get("values") or []
    if len(conds) < 2 or not values or len(conds) > MAX_LEVELS:
        return None
    rows = [r for r in values if len(r) == len(conds) and all(_ok(v) for v in r)]
    if not rows:
        return None
    means = [sum(r[j] for r in rows) / len(rows) for j in range(len(conds))]
    lines = rows if len(rows) <= MAX_PAIR_LINES else []
    return {"conditions": [str(c) for c in conds], "lines": lines, "means": means}


def _observed_expected(params: dict) -> dict | None:
    """Наблюдаемые и ожидаемые частоты по категориям (одномерный χ², Witte гл. 19)."""
    cells = [c for c in params.get("cells") or []
             if "category" in c and _ok(c.get("observed"), c.get("expected"))]
    if not cells or len(cells) > MAX_LEVELS:
        return None
    return {"labels": [str(c["category"]) for c in cells],
            "observed": [c["observed"] for c in cells],
            "expected": [c["expected"] for c in cells]}


def _frequency(params: dict) -> dict | None:
    """Таблица частот как график (Witte 2.8–2.10, стр. 39–42): сгруппированные
    классы — смежные столбцы по классам самой таблицы (гистограмма); категории
    и несгруппированные дискретные значения — столбцы с зазорами."""
    table = params.get("table") or []
    rows = [r for r in table if _ok(r.get("f"))]
    if not rows or len(rows) > 2 * MAX_LEVELS:
        return None
    return {"labels": [str(r.get("class")) for r in rows], "f": [r["f"] for r in rows],
            "adjacent": params.get("kind") == "grouped"}


def _witte_plots(method: str, result: dict) -> dict[str, Any]:
    params = result.get("parameters", {})
    builders = {"rm_anova": ("profiles", _profiles),
                "friedman": ("profiles", _profiles),
                "chi2_goodness_of_fit": ("observed_expected", _observed_expected),
                "frequency_table": ("frequency", _frequency)}
    if method not in builders:
        return {}
    key, build = builders[method]
    data = build(params)
    return {key: data} if data else {}


# --- Смешанные модели: средние, разности, случайные эффекты ---------------------------

MAX_CATERPILLAR = 60  # уровней одного случайного члена на графике


def _mixed_means(params: dict) -> dict[str, Any]:
    """Средние первого фактора ± SE и ДИ разностей по df Кенварда–Роджера
    маргинального теста этого фактора (стр. 437–441)."""
    fm = (params.get("factor_means") or [None])[0]
    if not fm:
        return {}
    means = means_from_rows([{"label": m["level"], "mean": m["mean"],
                              "ci_lower": m["mean"] - m["se"], "ci_upper": m["mean"] + m["se"]}
                             for m in fm["means"] if _ok(m.get("mean"), m.get("se"))],
                            back=False, interval="se")
    out: dict[str, Any] = {"means_ci": means} if means else {}
    ddf = next((r.get("ddf") for r in params.get("marginal") or []
                if str(r.get("term", "")).endswith(str(fm["factor"]))), None)
    alpha = params.get("alpha", 0.05)
    q = stats.t.ppf(1 - alpha / 2, ddf) if _ok(ddf) and ddf > 0 else stats.norm.ppf(1 - alpha / 2)
    if adjusted := differences_from(params.get("comparisons") or []):  # ДИ Тьюки–Крамера — те же, что у букв
        return out | {"differences": adjusted}
    items = [{"label": d["pair"], "diff": d["difference"], "lower": d["difference"] - q * d["sed"],
              "upper": d["difference"] + q * d["sed"]}
             for d in fm.get("differences") or [] if _ok(d.get("difference"), d.get("sed"))]
    if items and len(items) <= MAX_PAIRS:
        out["differences"] = {"items": items, "reference": 0.0, "kind": "diff"}
    return out


def _random_effects(params: dict) -> dict[str, Any]:
    """Caterpillar: оценки уровней случайных членов ± 1.96 SE, по возрастанию;
    Q-Q первого члена с ≥ 5 уровнями — нормальность случайных эффектов."""
    rows = [(r["term"], r["level"], r["blup"], r["se"]) for r in params.get("blup_table") or []]
    rows += [(r["term"], r["level"], r["b"], r["sd"]) for r in params.get("conditional_modes") or []]
    terms: dict[str, list] = {}
    for term, level, est, se in rows:
        if _ok(est, se):
            terms.setdefault(str(term), []).append([str(level), est, est - 1.96 * se, est + 1.96 * se])
    cat = [{"term": t, "items": sorted(items, key=lambda it: it[1])}
           for t, items in terms.items() if 2 <= len(items) <= MAX_CATERPILLAR]
    out: dict[str, Any] = {"caterpillar": cat} if cat else {}
    first = next((items for items in terms.values() if len(items) >= 5), None)
    if first:
        from core.stats.plotdata import qq_data, qq_with_band
        if qq := qq_data([it[1] for it in first]):
            out["blup_qq"] = qq_with_band(qq)
    return out


def summary_plots(method: str, result: dict) -> dict[str, Any]:
    """Графики-итоги метода из готового результата. Ключ со значением None —
    убрать график моста (кривые по группам заменяют одиночную кривую)."""
    out = {**_model_plots(method, result), **_comparison_plots(method, result),
           **_witte_plots(method, result)}
    params = result.get("parameters", {})
    if method == "multiple_regression":
        out.update(_regression_parts(result))
    if method == "mixed_model":
        out.update(_mixed_means(params))
    if method in ("mixed_model", "glmm_analysis"):
        out.update(_random_effects(params))
    if method == "gge_biplot":
        out.update(_gge(params))
    if method == "principal_components" and params.get("eigen"):
        out["pca"] = _pca(params)
    if method == "discriminant_analysis" and params.get("functions"):
        out["lda"] = _lda(params)
    if method == "cluster_analysis" and params.get("dendrogram"):
        out["cluster"] = _cluster(params)
    if method == "kendall_correlation" and params.get("tau"):
        line = params.get("line") or {}
        out["kendall"] = {"x": params["x"], "y": params["y"], "slope": line.get("slope"), "intercept": line.get("intercept")}
    if method == "partial_correlation" and params.get("points"):
        rows = params["comparison"]
        out["partial"] = {**params["points"], "x_name": params["x_name"], "y_name": params["y_name"], "ranks": params["coefficient"] == "spearman",
                          "controls": [r["control"] for r in params["controls"]], "r": [r["r"] for r in rows], "p": [r["p"] for r in rows]}
    if method == "cochran_q" and params.get("answers"):
        shares = params["shares"]
        out["cochran"] = {"success": params["success"], "conditions": params["conditions"], "letters": [r["letters"] for r in shares],
                          "shares": [[r["proportion"], r["ci_lower"], r["ci_upper"]] for r in shares], **params["answers"]}
    if method == "bland_altman" and params.get("points"):
        out["bland"] = _bland(params)
    if method == "icc" and params.get("measurements"):
        out["icc"] = {"known": params["kind"] != "oneway", "raters": params["raters"], **params["measurements"]}
    if method == "cohen_kappa" and params.get("agreement"):
        out["raters"] = {"first": params["first"], "second": params["second"], "levels": params["levels"],
                         "counts": params["table"]["counts"]}
    if method == "serial_regression" and params.get("fitted_table"):
        out["serial"] = _serial(params)
    if method == "censored_km" and params.get("curve"):
        out["cdf"] = _cdf(params)
    if method == "censored_regression" and params.get("groups"):
        out.update(_censored(params))
    if method == "cox_regression" and params.get("hazard_ratios"):
        out.update(_cox(params))
    if method == "kaplan_meier" and params.get("survival_table"):
        out["survival"] = _survival(params)
    if method == "path_analysis" and params.get("effects"):
        out.update(_path(result))
    if method == "stability_regression" and params.get("stability_rows"):
        rows = params["stability_rows"]
        out["stability"] = {"genotypes": params["genotypes"], "environments": params["environments"],
                            "index": params["environment_index"], "cell_means": params["cell_means"],
                            "grand_mean": params["grand_mean"], "b": [r["b"] for r in rows],
                            "mean": [r["mean"] for r in rows]}
    if method == "ammi_analysis" and "scores" in params:
        out["ammi"] = {k: params[k] for k in ("genotypes", "environments", "genotype_means",
                                               "environment_means", "grand_mean", "scores")}
        out["ammi"]["pct"] = [r["pct"] for r in params["ipca"][:2]]
    means = out.get("means_ci")
    if means and not means.get("numeric") and "lsd" not in means and method in _LSD_METHODS:
        if lsd := lsd_of(result.get("statistics", {}), result.get("parameters", {})):
            out["means_ci"] = {**means, "lsd": lsd}
    if out.get("means_ci") and (cld := _cld_for(out["means_ci"], result.get("parameters", {}))):
        kind = result.get("parameters", {}).get("letters_kind")
        out["means_ci"] = {**out["means_ci"], "letters": cld["letters"],
                           "letters_adjusted": cld["adjusted"], **({"letters_kind": kind} if kind else {})}
    _mark_scale(method, params, out)
    return out


_GGE_KEYS = ("genotypes", "environments", "genotype_name", "environment_name", "scores",
             "which_won_where", "mean_stability", "environment_vectors")


def _pca(params: dict) -> dict:
    """Осыпь, биплот и круг корреляций PCA: λ, трость в единицах λ, счета и нагрузки PC1–PC2."""
    eig = params["eigen"]
    total = sum(e["eigenvalue"] for e in eig) / (sum(e["percent"] for e in eig) / 100)
    two = len(eig) >= 2
    pts = [[s["PC1"], s.get("PC2", 0.0)] for s in params["scores"]]
    return {"pct": [e["percent"] for e in eig], "eigen": [e["eigenvalue"] for e in eig],
            "stick": [e["broken_stick"] * total / 100 for e in eig],
            "kaiser": total / len(params["variables"]), "variables": params["variables"],
            "loadings": [[row["PC1"], row.get("PC2", 0.0)] for row in params["loadings"]] if two else [],
            "scores": pts if two else [], "groups": [s["group"] for s in params["scores"]]
            if params["scores"] and "group" in params["scores"][0] else None}


def _lda(params: dict) -> dict:
    """Счета LD1 (× LD2), центроиды групп и структурные коэффициенты — для графика функций."""
    dims = min(2, len(params["functions"]))
    lds = [f"LD{k + 1}" for k in range(dims)]
    return {"pct": [f["percent"] for f in params["functions"]], "dims": dims,
            "scores": [[s[c] for c in lds] for s in params["scores"]],
            "groups": [s["group"] for s in params["scores"]], "levels": params["levels"],
            "centroids": [[c[k] for k in lds] for c in params["centroids"]],
            "structure": [[r[k] for k in lds] for r in params["structure"]], "variables": params["variables"]}


MAX_DENDRO = 500  # больше листьев — дендрограмма нечитаема, остаётся силуэт


def _cluster(params: dict) -> dict:
    """Дендрограмма (отрезки, листья, линия отсечения k) и средняя ширина силуэта по k."""
    h, k = params["heights"], params["k"]
    dn = params["dendrogram"]
    draw = len(dn["leaves"]) <= MAX_DENDRO
    return {"icoord": dn["icoord"] if draw else [], "dcoord": dn["dcoord"] if draw else [],
            "leaves": dn["leaves"] if draw else [], "cut": (h[-k] + h[-k + 1]) / 2 if k >= 2 else None,
            "silhouette": [[s["k"], s["width"]] for s in params["silhouette"]], "k": k}


def _bland(params: dict) -> dict:
    """Бланд–Альтман: точки, сдвиг и пределы с ДИ, допуск; наклон [a, b] — только значимый (для отношения — в логарифмах)."""
    lines = {r["line"]: [r["estimate"], r["ci_lower"], r["ci_upper"]] for r in params["limits"]}
    p, verdict, trend = params["points"], params.get("verdict"), params.get("trend")
    return {"ratio": params["scale"] == "ratio", "first": params["first"], "second": params["second"], "mean": p["mean"],
            "difference": p["difference"], "a": p["first"], "b": p["second"], "units": p["unit"], **lines,
            "allowed": [verdict["allowed_lower"], verdict["allowed_upper"]] if verdict else None,
            "trend": [trend["intercept"], trend["slope"]] if trend and trend["p"] < params["alpha"] else None}


def _moment(time: float | str) -> float:
    """Место на оси: число; 2024 — год, 2024-03 — 12·год + месяц, 2024-03-01 — номер дня."""
    if not isinstance(time, str):
        return time
    parts = [int(p) for p in time.split("-")]
    return parts[0] if len(parts) == 1 else 12 * parts[0] + parts[1] if len(parts) == 2 else date(*parts).toordinal()


def _serial(params: dict) -> dict:
    """Ряды с линией модели (до шести) и автокорреляция остатков до и после учёта ρ."""
    rows = params["fitted_table"]
    names = list(dict.fromkeys(r.get("unit", "") for r in rows))[:6]
    series = [{"name": n, "points": [[_moment(r["time"]), r["observed"], r["fitted"]] for r in rows if r.get("unit", "") == n]} for n in names]
    return {"time_name": params["time_name"] or "", "time_unit": params["time_unit"], "value_name": params["value_name"],
            "series": series, "acf": params["acf"]}


def _cdf(params: dict) -> dict:
    """Ступеньки доли проб не выше y по группам и пределы ненайденных значений на кривой."""
    groups = []
    for g in params["groups"]:
        own = [r for r in params["curve"] if r.get("group", "") == g["group"]]
        groups.append({"name": g["group"], "median": g["median"], "unresolved": g["unresolved"],
                       "steps": [[r["value"], r["cdf"], r["ci_lower"], r["ci_upper"]] for r in own],
                       "limits": [[r["value"], r["cdf"]] for r in own if r["below"]]})
    return {"value_name": params["value_name"], "log": all(r["value"] > 0 for r in params["curve"]), "groups": groups,
            "thresholds": sorted({r["threshold"] for r in params.get("above") or []})}


def _censored(params: dict) -> dict:
    """Обнаруженные значения, пределы и средние с ДИ по группам; Q–Q остатков по обнаруженным."""
    groups = []
    for g in params["groups"]:
        own = [r for r in params["values"] if r.get("group", "") == g["group"]]
        groups.append({"name": g["group"], "mean": g["estimate"], "lower": g["ci_lower"], "upper": g["ci_upper"],
                       "seen": [r["value"] for r in own if not r["below_limit"]],
                       "limits": [r["value"] for r in own if r["below_limit"]]})
    out: dict[str, Any] = {"censored": {"value_name": params["value_name"], "log": params["distribution"] == "lognormal",
                                        "groups": groups}}
    qq = params.get("residual_qq") or {}
    if len(qq.get("sample", [])) >= 5:
        out["qq"] = {"theoretical_quantiles": qq["theoretical"], "sample_quantiles": qq["sample"]}
    return out


def _cox(params: dict) -> dict:
    """HR с ДИ (forest на логарифмической оси) и остатки Шёнфельда против времени — до шести членов."""
    items = [{"label": r["term"], "diff": r["hr"], "lower": r["ci_lower"], "upper": r["ci_upper"]}
             for r in params["hazard_ratios"] if _ok(r["hr"], r["ci_lower"], r["ci_upper"])]
    out: dict[str, Any] = {}
    if items and len(items) <= MAX_PAIRS:
        out["differences"] = {"items": items, "reference": 1.0, "kind": "ratio", "title": "hazard", "axis": "axis.hazard"}
    panels = []
    for r in (params.get("schoenfeld") or [])[:6]:
        points = [[x, y] for x, y in zip(r["time"], r["value"])]
        panels.append({"name": r["term"], "time_name": params["time_name"], "points": points, "level": r["coef"],
                       "smooth": _smooth(points)})
    return out | ({"schoenfeld": panels} if panels else {})


def _nice_step(top: float, parts: int = 6) -> float:
    """Шаг оси 1, 2, 2.5 или 5 × 10ᵏ: не больше parts делений до top."""
    raw = max(top, 1e-12) / parts
    base = 10 ** math.floor(math.log10(raw))
    return next(m * base for m in (1, 2, 2.5, 5, 10) if m * base >= raw * (1 - 1e-9))


def _survival(params: dict) -> dict:
    """Ступеньки S(t) с ДИ, отметки цензуры и число объектов под риском в делениях оси времени."""
    rows = params["survival_table"]
    top = max(r["time"] for r in rows)
    step = _nice_step(top)
    ticks = [round(step * i, 10) for i in range(int(top / step + 1e-9) + 1)]
    groups = []
    for g in params["groups"]:
        own = [r for r in rows if r.get("group", "") == g["group"]]
        groups.append({"name": g["group"], "median": g["median"],
                       "steps": [[r["time"], r["survival"], r["ci_lower"], r["ci_upper"]] for r in own],
                       "censored": [[r["time"], r["survival"]] for r in own if r["censored"]],
                       "at_risk": [g["n"] - sum(r["events"] + r["censored"] for r in own if r["time"] < t) for t in ticks]})
    return {"time_name": params["time_name"], "max": top, "step": step, "ticks": ticks, "groups": groups}


def _path(result: dict) -> dict:
    """Путевая диаграмма, разложение корреляций и ДИ прямых эффектов."""
    params = result["parameters"]
    rows = params["effects"]
    return {"path": {"response": params["response"], "variables": params["variables"], "r": [r["r"] for r in rows],
                     "direct": [r["direct"] for r in rows], "paths": params["paths"],
                     "correlations": params["correlations"], "residual": result["statistics"]["residual_effect"]},
            "coefficients": {"items": [{"label": r["variable"], "diff": r["direct"], "lower": r["ci_lower"],
                                        "upper": r["ci_upper"]} for r in rows], "reference": 0.0, "kind": "diff"}}


def _gge(params: dict) -> dict:
    """Четыре вида GGE-биплота берут координаты прямо из результата."""
    if "scores" not in params:
        return {}
    pct = params.get("pct") or []
    return {"gge": {**{k: params[k] for k in _GGE_KEYS if k in params}, "pct": pct[:2]}}


def _cld_for(means: dict, params: dict) -> dict | None:
    """Буквы к средним графика: из таблицы того же члена модели или общие;
    только если буква есть у каждой точки."""
    term = means.get("term")
    tables = [tb for tb in params.get("tables") or [] if term and tb.get("term") == term]
    if tables and "letters_adjusted" in tables[0]:
        letters = {str(r.get("label")): r["letters"] for r in tables[0]["rows"] if "letters" in r}
        adjusted = tables[0]["letters_adjusted"]
    else:
        letters, adjusted = params.get("letters") or {}, params.get("letters_adjusted", False)
    labels = {it["label"] for it in means.get("items", [])}
    return {"letters": letters, "adjusted": adjusted} if letters and labels <= set(letters) else None


# Методы, чья статистика ``lsd`` относится к тем же средним, что на графике.
_LSD_METHODS = {"rcbd_anova", "rcbd_subsampling_anova", "bibd_anova", "treatment_means"}
