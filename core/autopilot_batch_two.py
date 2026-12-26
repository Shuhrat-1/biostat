"""Автопилот: два фактора и несколько откликов — сводная таблица и прогон проверки на каждый отклик.

Раскладку каждого отклика решает ``autopilot_two`` (у откликов бывают разные пропуски), числа таблицы даёт
``batch_group_comparison`` со вторым фактором. Главный вопрос — взаимодействие, и выводы идут от него: у каких откликов
«сорт» надо сравнивать отдельно при каждой «дозе», а у каких можно говорить о среднем действии фактора.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from core import autopilot as ap
from core.autopilot import Step, _note
from core.autopilot_two import TwoWay, main_step, two_way
from core.validation.types import is_missing, parse_number


def run_batch_two(table: Any, roles: dict, opts: dict, keep: list | None) -> dict:
    """Отчёт по двум факторам и нескольким откликам; раскладка главного отклика уже проверена в ``fallback``."""
    found = ap.prepare(table, "compare", roles)
    block = found["block"] if opts["use_block"] else None
    names = [r for r in ap.responses_of(roles, opts) if r != opts["factor_b"]]
    layouts = {r: two_way(table, roles | {"value": r}, opts, block) for r in names}
    lay = layouts[names[0]]
    done = [ap._execute(table, step, opts["alpha"], keep) for step in _steps(layouts, lay, opts)]
    checks = [_check(table, step, layouts[r]) for r, step in zip(names, done[1:])]
    fired = ap._fired(table, {"value": lay.value, "group": lay.a, "block": lay.block or ""})
    columns = {k: v for k, v in lay.columns.items() if k != "value"} | {r: r for r in names}
    return {"goal": "compare", "options": opts | {"responses": names}, "steps": done,
            "decisions": _decisions(done[0]["result"], lay, found, len(names)), "data": ap._data(table, columns),
            "means": [], "checks": checks, "conclusions": _conclusions(done[0]["result"], lay, opts["alpha"]),
            "limitations": _limitations(table, done, lay, checks, fired, opts)}


def _steps(layouts: dict[str, TwoWay], lay: TwoWay, opts: dict) -> list[Step]:
    """Сводная таблица и основной метод каждого отклика — ради остатков."""
    extra = {"factor_b": lay.b, "block": lay.block, "whole_plot": lay.whole}
    params = {"responses": "\n".join(layouts), "correction": "holm", "alpha": opts["alpha"]}
    main = Step("batch_group_comparison", {"group": lay.a, **{k: v for k, v in extra.items() if v}}, params,
                leaf=ap.LEAVES["batch_group_comparison"])
    single = [main_step(own)[0] for own in layouts.values()]
    return [main, *(Step(s.method, s.columns, s.params, role="diagnostics") for s in single)]


def _decisions(res: dict, lay: TwoWay, found: dict, m: int) -> list[dict]:
    mixed = next((w["params"]["responses"] for w in res["warnings"] if w["code"] == "batch_two_reml"), None)
    return [_note("block_used", c=lay.block, source=found["block_source"]) if lay.block else _note("block_none"),
            _note("two_levels", b=lay.b, ka=len({p[0] for p in lay.pairs}), kb=len({p[1] for p in lay.pairs})),
            *([_note("two_whole", c=lay.whole)] if lay.whole else []), _note("tb_model", m=m, a=lay.a, b=lay.b),
            *([_note("batch_mixed", responses=mixed)] if mixed else []), _note("tb_holm", m=m)]


# --- Проверка ----------------------------------------------------------------------------------------


def _cells(table: Any, lay: TwoWay) -> list[np.ndarray]:
    """Значения отклика по сочетаниям факторов."""
    out: dict[tuple[str, str], list[float]] = {}
    for raw, a, b in zip(*(table.column_values(c) for c in (lay.value, lay.a, lay.b))):
        value = None if is_missing(raw) else parse_number(raw, table.dialect.decimal)
        if value is not None and not is_missing(a) and not is_missing(b):
            out.setdefault((a.strip(), b.strip()), []).append(value)
    return [np.asarray(v) for v in out.values()]


def _check(table: Any, step: dict, lay: TwoWay) -> dict:
    """Отклик: нормальность остатков, разброс внутри сочетаний, выбросы — диагностика, метод не меняется."""
    from scipy import stats

    from core.stats.hypothesis import levene_p_value

    groups, res = _cells(table, lay), step["result"]
    plots = (res.get("parameters") or {}).get("plots") or {}
    if "std_residuals" in plots:
        z = resid = np.asarray(plots["std_residuals"], dtype=float)
    elif step["method"] == "mixed_model" and plots:
        resid, z = ap._mixed_residuals(res)
    else:
        resid = np.concatenate([g - g.mean() for g in groups])
        sd = np.sqrt((resid ** 2).sum() / max(resid.size - len(groups), 1))
        z = resid / sd if sd else np.zeros_like(resid)
    normal = float(stats.shapiro(resid).pvalue) if 3 <= resid.size <= 5000 and np.ptp(resid) > 0 else None
    return _note("response_check", response=lay.value, normality=normal, variances=levene_p_value(*groups),
                 outliers=int(np.sum(np.abs(z) > ap.OUTLIER_Z)), failed=ap._errors(res))


# --- Выводы и ограничения ------------------------------------------------------------------------------


def _conclusions(res: dict, lay: TwoWay, alpha: float) -> list[dict]:
    """Взаимодействие по всем откликам; главные эффекты — только у откликов, где его не обнаружено."""
    rows = {r["response"]: r["effects"] for r in res["parameters"].get("two_rows") or [] if r["effects"]}
    if not rows:
        return [_note("refused")]
    names = {"a": lay.a, "b": lay.b}
    depends = [r for r, e in rows.items() if e["ab"]["p_adj"] < alpha]
    rest = [r for r in rows if r not in depends]
    out = [_note("tb_depends", **names, k=len(depends), m=len(rows), responses=", ".join(depends)) if depends
           else _note("tb_parallel", **names, m=len(rows))]
    for effect, factor in names.items() if rest else ():
        found = [r for r in rest if rows[r][effect]["p_adj"] < alpha]
        out.append(_note("tb_main", c=factor, k=len(found), m=len(rest), responses=", ".join(found)) if found
                   else _note("tb_main_none", c=factor, m=len(rest)))
    return out


def _limitations(table: Any, done: list[dict], lay: TwoWay, checks: list[dict], fired: list[dict], opts: dict) -> list[dict]:
    rows = [r["effects"] for r in done[0]["result"]["parameters"].get("two_rows") or [] if r["effects"]]
    df = round(min((e["df2"] for r in rows for e in r.values()), default=ap.GOOD_DF), 1)
    out = [] if df >= ap.GOOD_DF else [_note("few_df" if df < ap.MIN_DF else "low_df", df=df)]
    out += [_note("not_multivariate", m=len(checks)), *ap._doubts(checks, opts["alpha"], blocks=True)]
    if lay.block and not lay.whole:
        out.append(_note("two_random"))
    others = [f for f in ap._free_factors(table, {"value": lay.value, "group": lay.a, "block": lay.block or ""}) if f != lay.b]
    if others and lay.most > 1:
        out.append(_note("two_other", factors=", ".join(others)))
    if (control := ap._control(fired)) is not None:
        out.append(_note("control_two", control=control))
    return out + ([_note("causality")] if opts["context"] == "observation" else [])
