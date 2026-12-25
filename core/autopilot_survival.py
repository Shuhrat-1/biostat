"""Автопилот, цель «Время до события» (решение 22.12.2026).

Каплан–Мейер всегда; группы сравнивает лог-ранговый тест (блоки — страты). Рядом регрессия Кокса: во
сколько раз чаще событие. Когда объекты стоят в чашках, клетках или делянках (кластер) либо выбраны числовые
переменные, лог-ранговый тест этого не учитывает — вывод берётся из Кокса.

Тексты — коды с параметрами, как в core/autopilot.py.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from core.autopilot import LEAVES, Step, _data, _errors, _execute, _fired, _levels, _note
from core.validation.types import is_missing

EVENTS_PER_TERM = 10  # как в core/stats/cox.py: Peduzzi et al. 1995
MIN_CLUSTERS = 20  # как в core/stats/cox.py


# --- До запуска ---------------------------------------------------------------------------------


def prepare_survival(table: Any, roles: dict) -> dict:
    """Блок по имени, кластер внутри групп, число групп и какое значение — событие. Контроль Кокс берёт опорной группой сам."""
    from core.stats.levels import natural_key
    from core.stats.survival import guess_event_level

    group, event = roles.get("group"), roles.get("event")
    fired = _fired(table, {"value": roles["value"], "group": group}) if group and roles.get("value") else []
    names = [s["message"]["params"]["c"] for s in fired if s["id"] == "B1.1" and s["message"]["params"].get("n", 1) == 1]
    block = roles.get("block") or next((c for c in names if c not in roles.values()), None)
    levels = sorted(set(_labels(table, event)) - {""}, key=natural_key) if event else []
    unit = _nested_column(table, group, {*roles.values(), block}) if group else None
    return {"block": block, "block_source": ("role" if roles.get("block") else "B1.1") if block else None,
            "control": None, "levels": _levels(table, group) if group else None, "unit": unit,
            "event_levels": levels, "event_value": guess_event_level(levels, event) if len(levels) in (1, 2) else None}


def _labels(table: Any, column: str) -> list[str]:
    return ["" if is_missing(v) else str(v).strip() for v in table.column_values(column)]


def _nested_column(table: Any, group: str, skip: set) -> str | None:
    """Колонка меток внутри групп: каждый её уровень — в одной группе и из нескольких строк, в группе уровней ≥ 2."""
    groups = _labels(table, group)
    for p in table.profiles:
        if p.name in skip or p.detected_type.value != "categorical":
            continue
        where: dict[str, list[str]] = {}
        for lv, g in zip(_labels(table, p.name), groups):
            if lv and g:
                where.setdefault(lv, []).append(g)
        homes = [g[0] for g in where.values()]
        if where and all(len(set(g)) == 1 and len(g) > 1 for g in where.values()) \
                and min(homes.count(g) for g in set(groups) - {""}) >= 2:
            return p.name
    return None


# --- План ---------------------------------------------------------------------------------------


def plan_survival(table: Any, roles: dict, opts: dict) -> tuple[list[Step], list[dict]]:
    """Каплан–Мейер и, если есть с чем, Кокс; порядок шагов — главный первым."""
    found = prepare_survival(table, roles)
    group = roles.get("group")
    block = found["block"] if opts.get("use_block", True) else None
    unit = found["unit"] if opts.get("use_unit", True) else None
    extra = [c for c in opts.get("responses") or [] if c not in roles.values()]
    cols = {k: v for k, v in (("value", roles["value"]), ("event", roles["event"]), ("group", group), ("block", block)) if v}
    event = {"event_value": str(opts.get("event_value") or found["event_value"] or "")}
    alpha = {"alpha": opts["alpha"]}
    by_cox = bool(group and unit) or bool(extra)
    decisions = [_note("block_used", c=block, source=found["block_source"])] if block else [] if unit else [_note("block_none")]
    decisions.append(_note("sv_km"))
    km = Step("kaplan_meier", cols, {**event, "test": "logrank", "correction": "holm", **alpha},
              "companion" if by_cox else "main", LEAVES["kaplan_meier"])
    if not group and not extra:
        return [km], [*decisions, _note("sv_one_curve")]
    cox = Step("cox_regression", {**cols, **({"unit": unit} if unit and group else {})},
               {**event, "covariates": "".join(f"{c}\n" for c in extra), "correction": "holm", **alpha},
               "main" if by_cox else "companion", LEAVES["cox_regression"])
    if unit and group:
        decisions.append(_note("sv_unit", c=unit))
    if extra:
        decisions.append(_note("sv_covariates", cols=", ".join(extra)))
    decisions.append(_note("sv_by_cox" if by_cox else "sv_by_logrank"))
    return ([cox, km] if by_cox else [km, cox]), decisions


def run_survival(table: Any, roles: dict, opts: dict, keep: list | None) -> dict:
    """Отчёт в той же форме, что у core.autopilot.run."""
    steps, decisions = plan_survival(table, roles, opts)
    done = [_execute(table, st, opts["alpha"], keep) for st in steps]
    used = {**steps[0].columns, **{c: c for c in opts.get("responses") or []}}
    return {"goal": "survival", "options": opts, "steps": done, "decisions": decisions, "data": _data(table, used),
            "means": [], "checks": survival_checks(done), "conclusions": survival_conclusions(done, opts["alpha"]),
            "limitations": survival_limitations(table, done, opts)}


# --- Проверка, выводы, ограничения -----------------------------------------------------------------


def _step(done: list[dict], method: str) -> dict | None:
    """Результат метода, если он посчитан без отказа."""
    res = next((d["result"] for d in done if d["method"] == method), None)
    return None if _errors(res) else res


def _codes(res: dict | None) -> set[str]:
    return {w["code"] for w in (res or {}).get("warnings") or []}


def _global_ph(cox: dict | None) -> float | None:
    """P общего теста пропорциональности рисков."""
    rows = (cox or {}).get("parameters", {}).get("proportional_hazards") or []
    return rows[0]["p"] if len(rows) == 1 else next((r["p"] for r in rows if not r.get("term")), None)


def survival_checks(done: list[dict]) -> list[dict]:
    km, cox = _step(done, "kaplan_meier"), _step(done, "cox_regression")
    out = []
    if km:
        st = km["statistics"]
        out.append(_note("sv_events", events=st["n_events"], n=km["n"], censored=st["n_censored"]))
    if cox:
        out.append(_note("sv_per_term", k=round(cox["statistics"]["n_events"] / len(cox["parameters"]["hazard_ratios"]), 1)))
    if (p := _global_ph(cox)) is not None:
        out.append(_note("sv_ph", p=p))
    return out


def survival_conclusions(done: list[dict], alpha: float) -> list[dict]:
    main, km, cox = done[0], _step(done, "kaplan_meier"), _step(done, "cox_regression")
    if _errors(main["result"]):
        return [_note("refused")]
    unbounded = "cox_infinite" in _codes(cox)  # HR нет: судим по лог-ранговому тесту, как сказано в ограничениях
    if main["method"] == "cox_regression" and not unbounded:
        out = _cox_group(cox, alpha)
    elif km and km.get("p_value") is not None:
        st = km["statistics"]
        out = [_note("sv_differ_logrank" if km["p_value"] < alpha else "sv_same_logrank", chi2=st["chi2"], df=st["df"], p=km["p_value"])]
    else:
        out = []
    out += _medians(km)
    if cox:
        out += _ratios(cox, main["columns"].get("group"))
    pairs = (km if unbounded and km else main["result"])["parameters"].get("pairwise") or []
    if len(pairs) > 1:
        out.append(_note("sv_pairs", total=len(pairs), significant=sum((r.get("p_adjusted") or 1) < alpha for r in pairs)))
    return out


def _cox_group(cox: dict, alpha: float) -> list[dict]:
    """Вклад фактора в модель Кокса: все его группы сразу."""
    group = cox["parameters"].get("group_name")
    row = next((r for r in cox["parameters"]["term_tests"] if r["term"] == group), None) if group else None
    if row is None or row["p"] is None:
        return []
    return [_note("sv_differ_cox" if row["p"] < alpha else "sv_same_cox", chi2=row["chi2"], df=row["df"], p=row["p"])]


def _medians(km: dict | None) -> list[dict]:
    rows = (km or {}).get("parameters", {}).get("groups") or []
    if len(rows) == 1:
        r = rows[0]
        return [_note("sv_median", median=r["median"], ci=[r["median_lower"], r["median_upper"]])] if r["median"] is not None \
            else [_note("sv_median_none")]
    text = ", ".join(f"{r['group']} — {r['median']:g}" for r in rows if r["median"] is not None)
    never = ", ".join(r["group"] for r in rows if r["median"] is None)
    return ([_note("sv_medians", items=text)] if text else []) + ([_note("sv_medians_none", items=never)] if never else [])


def _ratios(cox: dict, group: str | None) -> list[dict]:
    """HR двух групп (для трёх и больше — таблица пар) и каждой числовой переменной."""
    par = cox["parameters"]
    rows = [r for r in par["hazard_ratios"] if r["hr"] is not None and r["ci_lower"] is not None and r["ci_upper"] is not None]
    numeric = [r for r in rows if r["term"] in par["variables"]]
    groups = [r for r in par["hazard_ratios"] if r["term"] not in par["variables"]]
    out = []
    if group and len(groups) == 1 and groups[0] in rows:
        r = groups[0]
        out.append(_note("sv_hr", term=r["term"], hr=r["hr"], ci=[r["ci_lower"], r["ci_upper"]]))
    return out + [_note("sv_hr_covariate", term=r["term"], hr=r["hr"], ci=[r["ci_lower"], r["ci_upper"]], p=r["p"]) for r in numeric]


def survival_limitations(table: Any, done: list[dict], opts: dict) -> list[dict]:
    """Риски непропорциональны; событий мало; мало кластеров; цензура раньше конца опыта; HR уходит в бесконечность."""
    km, cox = _step(done, "kaplan_meier"), _step(done, "cox_regression")
    out, codes = [], _codes(km) | _codes(cox)
    if (p := _global_ph(cox)) is not None and p < opts["alpha"]:
        out.append(_note("sv_nonproportional", p=p))
    if cox:
        terms = len(cox["parameters"]["hazard_ratios"])
        if cox["statistics"]["n_events"] < EVENTS_PER_TERM * terms:
            out.append(_note("sv_few_events", events=cox["statistics"]["n_events"], terms=terms))
        if (g := cox["parameters"].get("n_clusters")) and g < MIN_CLUSTERS:
            out.append(_note("sv_few_clusters", g=g))
    out += [_note(code) for warn, code in (("cox_infinite", "sv_infinite"), ("survival_few_expected", "sv_few_expected"))
            if warn in codes]
    if km and (early := _early_censored(table, done[0]["columns"], km["parameters"]["event_value"])):
        out.append(_note("sv_early_censoring", n=early))
    if opts["context"] == "observation":
        out.append(_note("causality"))
    return out


def _early_censored(table: Any, cols: dict, event_value: str) -> int:
    """Объектов, выбывших без события раньше последнего срока: их выбытие не должно зависеть от риска."""
    (times,) = table.aligned_numeric([cols["value"]])
    time = np.asarray(times, dtype=float)
    lost = np.array([lv not in ("", event_value) for lv in _labels(table, cols["event"])]) & np.isfinite(time)
    return int(np.sum(lost & (time < np.nanmax(time))))
