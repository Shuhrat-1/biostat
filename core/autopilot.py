"""Автопилот: цель и главные роли → методы по дереву, спутники, проверка, выводы, ограничения.

Исполнитель не угадывает вопрос: цель («сравнить группы», «найти связь») и роли задаёт
пользователь. Дальше — детерминированные правила (решение 20.12.2026):

- сравнение групп без блоков: Уэлч по умолчанию (t-тест Уэлча для 2 групп, ANOVA Уэлча
  с Геймсом–Хауэллом для ≥ 3); тесты допущений — диагностика, метод они не переключают;
- есть блок (роль или найден картой, B1.8 / B1.1): ANOVA с блоками и сравнения по модели
  с блоками — все пары (Тьюки), с контролем — Даннет, если так задано в плане;
- связь: простая регрессия, диагностика остатков и влияния; при повторах x (A2.1) —
  проверка неадекватности прямой.

Тексты не собираются здесь: шаги, развилки, проверки, выводы и ограничения — коды с
параметрами, сайт переводит их на язык интерфейса. Поэтому текст не расходится с числами.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.runner import run_method
from core.validation import recognizers  # noqa: F401  (регистрация правил карты)
from core.validation.recognize import recognize

# Метод → (модуль ядра, вид вызова core/runner.py) — как у сайта (web/src/pyodide/bridge.ts).
METHODS: dict[str, tuple[str, str]] = {
    "two_sample_t": ("core.stats.hypothesis", "two_groups"),
    "one_way_anova": ("core.stats.anova", "many_groups"),
    "welch_anova": ("core.stats.oneway", "many_groups"),
    "rcbd_anova": ("core.stats.blocking", "blocked"),
    "mean_comparisons": ("core.stats.multcomp", "structured"),
    "simple_linear_regression": ("core.stats.regression", "xy"),
    "regression_details": ("core.stats.linear_regression", "xy"),
    "regression_diagnostics": ("core.stats.regression_checks", "xy"),
}
# Лист карты метода (decisionTree.json): сайт рисует путь от корня до него.
LEAVES = {"two_sample_t": "B4a.t", "welch_anova": "B4b.welch", "rcbd_anova": "B4b.rcbd",
          "simple_linear_regression": "A3.slr", "regression_details": "A3.details",
          "regression_diagnostics": "A4.diag"}
MIN_DF, GOOD_DF = 10, 20  # правило 10–20 остаточных df (Welham, стр. 245, 521)
GOALS = ("compare", "relate")


@dataclass
class Step:
    """Прогон автопилота: метод, роли, параметры и его место в отчёте."""

    method: str
    columns: dict[str, str]
    params: dict[str, Any] = field(default_factory=dict)
    role: str = "main"  # main · pairs · companion · diagnostics
    leaf: str | None = None


def _note(code: str, **params: Any) -> dict:
    return {"code": code, "params": params}


# --- До запуска: что карта нашла в данных ---------------------------------------------------


def prepare(table: Any, goal: str, roles: dict[str, str]) -> dict:
    """Блок, найденный картой, контроль среди групп и число уровней — для строки ролей."""
    if goal != "compare" or not (roles.get("value") and roles.get("group")):
        return {"block": None, "block_source": None, "control": None, "levels": None}
    fired = _fired(table, {"value": roles["value"], "group": roles["group"]})
    block, source = roles.get("block"), "role" if roles.get("block") else None
    if not block:
        block, source = _found_block(fired)
    return {"block": block, "block_source": source, "control": _control(fired),
            "levels": _levels(table, roles["group"])}


def _fired(table: Any, roles: dict[str, str]) -> list[dict]:
    return recognize(table, {k: v for k, v in roles.items() if v}, cls="structural")["fired"]


def _found_block(fired: list[dict]) -> tuple[str | None, str | None]:
    """Полные блоки по раскладке (B1.8: каждый вариант раз в каждом уровне) или по имени (B1.1)."""
    for sig in fired:
        p = sig["message"]["params"]
        if sig["id"] == "B1.8" and {"c", "t", "b"} <= set(p):
            return p["c"], "B1.8"
    for sig in fired:
        p = sig["message"]["params"]
        if sig["id"] == "B1.1" and p.get("n", 1) == 1:
            return p["c"], "B1.1"
    return None, None


def _control(fired: list[dict]) -> str | None:
    return next((s["message"]["params"]["lv"] for s in fired if s["id"] == "B2.4"), None)


def _levels(table: Any, column: str) -> int:
    return next((p.n_unique for p in table.profiles if p.name == column), 0)


# --- План: шаги и развилки -------------------------------------------------------------------


def plan_compare(table: Any, roles: dict, opts: dict) -> tuple[list[Step], list[dict]]:
    """Шаги сравнения групп и развилки с причинами."""
    found = prepare(table, "compare", roles)
    value, group = roles["value"], roles["group"]
    block = found["block"] if opts.get("use_block", True) else None
    decisions = [_note("block_used", c=block, source=found["block_source"]) if block
                 else _note("block_none"), _note("levels", k=found["levels"])]
    control = found["control"] if opts.get("comparisons") == "control" else None
    if block:
        cols = {"value": value, "group": group, "block": block}
        decisions.append(_note("rcbd"))
        return [Step("rcbd_anova", cols, leaf=LEAVES["rcbd_anova"]),
                _pairs_step(cols, control, decisions)], decisions
    cols = {"value": value, "group": group}
    if found["levels"] == 2:
        decisions.append(_note("welch_t"))
        return [Step("two_sample_t", cols, {"variant": "welch"}, leaf=LEAVES["two_sample_t"])], decisions
    decisions.append(_note("welch_anova"))
    steps = [Step("welch_anova", cols, leaf=LEAVES["welch_anova"]),
             Step("one_way_anova", cols, role="diagnostics")]
    if control:
        steps.append(_pairs_step(cols, control, decisions))
    else:
        decisions.append(_note("pairs_games_howell"))
    return steps, decisions


def _pairs_step(cols: dict, control: str | None, decisions: list[dict]) -> Step:
    if control:
        decisions.append(_note("pairs_dunnett", control=control))
        return Step("mean_comparisons", cols, {"procedure": "dunnett", "control": control}, "pairs", "B5.dunnett")
    decisions.append(_note("pairs_tukey"))
    return Step("mean_comparisons", cols, {"procedure": "tukey"}, "pairs", "B5.mc_tukey")


def plan_relate(table: Any, roles: dict) -> tuple[list[Step], list[dict]]:
    """Шаги связи: прямая, диагностика, неадекватность прямой при повторах x (A2.1)."""
    cols = {"x": roles["x"], "y": roles["y"]}
    decisions = [_note("slr")]
    steps = [Step("simple_linear_regression", cols, leaf=LEAVES["simple_linear_regression"]),
             Step("regression_diagnostics", cols, role="diagnostics", leaf=LEAVES["regression_diagnostics"])]
    repeat = next((s for s in _fired(table, cols) if s["id"] == "A2.1"), None)
    if repeat:
        decisions.append(_note("lack_of_fit", k=repeat["message"]["params"].get("k")))
        steps.append(Step("regression_details", cols, {"lack_of_fit": "yes"}, "companion",
                          LEAVES["regression_details"]))
    return steps, decisions


# --- Запуск и отчёт ----------------------------------------------------------------------------


def run(table: Any, goal: str, roles: dict[str, str], options: dict | None = None,
        keep: list | None = None) -> dict:
    """Отчёт автопилота: шаги с результатами, развилки, данные, проверка, выводы, ограничения.

    ``keep`` — список, куда складываются объекты StatResult шагов (для графиков сайта).
    """
    if goal not in GOALS:
        raise ValueError(f"Цель автопилота: {GOALS}")
    opts = {"use_block": True, "comparisons": "all", "alpha": 0.05, "context": "unknown"} | (options or {})
    steps, decisions = plan_compare(table, roles, opts) if goal == "compare" else plan_relate(table, roles)
    done = [_execute(table, step, opts["alpha"], keep) for step in steps]
    fired = _fired(table, steps[0].columns)
    return {"goal": goal, "options": opts, "steps": done, "decisions": decisions,
            "data": _data(table, steps[0].columns), "means": _means(table, steps[0].columns, done),
            "checks": _checks(done), "conclusions": _conclusions(goal, done, opts["alpha"]),
            "limitations": _limitations(goal, done, fired, opts)}


def _execute(table: Any, step: Step, alpha: float, keep: list | None) -> dict:
    module, kind = METHODS[step.method]
    params = dict(step.params)
    if step.method in ("rcbd_anova", "mean_comparisons"):
        params.setdefault("alpha", alpha)
    stat = run_method(table, step.method, step.columns, params, module=module, kind=kind)
    if keep is not None:
        keep.append(stat)
    return {"method": step.method, "module": module, "kind": kind, "columns": step.columns,
            "params": params, "role": step.role, "leaf": step.leaf, "result": stat.to_dict()}


def _data(table: Any, columns: dict[str, str]) -> dict:
    """Строки файла, роли и числовые колонки, которые автопилот не использовал."""
    used = set(columns.values())
    numeric = [p.name for p in table.profiles if p.detected_type.value == "numeric"]
    missing = {c: next(p.n_missing for p in table.profiles if p.name == c) for c in used}
    return {"rows": table.n_rows, "missing": missing, "unused_numeric": [c for c in numeric if c not in used]}


def _means(table: Any, columns: dict[str, str], done: list[dict]) -> list[dict]:
    """Средние, SE и n по группам в порядке уровней сайта; буквы — из сравнений (если есть)."""
    if "group" not in columns:
        return []
    source = _main(done, "pairs") or _main(done) or {}
    letters = (source.get("parameters") or {}).get("letters") or {}
    model = {m["level"]: m for m in (source.get("parameters") or {}).get("means") or []}
    out = []
    for level, values in table.groups_by(columns["value"], columns["group"]).items():
        arr = np.asarray(values, dtype=float)
        se = float(arr.std(ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else None
        row = {"level": level, "mean": float(arr.mean()), "se": se, "n": int(arr.size),
               "letter": letters.get(level), "se_basis": "group"}
        if level in model:  # с блоками: средние и SE по модели (общая ошибка), как у сравнений
            row.update(mean=model[level]["mean"], se=model[level].get("se"), se_basis="model")
        out.append(row)
    return out


def _main(done: list[dict], role: str = "main") -> dict | None:
    return next((d["result"] for d in done if d["role"] == role), None)


def _errors(result: dict | None) -> bool:
    return result is None or any(w.get("severity") == "error" for w in result.get("warnings") or [])


# --- Проверка: допущения как диагностика ---------------------------------------------------------


def _checks(done: list[dict]) -> list[dict]:
    """Нормальность остатков, однородность дисперсий, выбросы и влияние — без смены метода."""
    out: list[dict] = []
    for d in done:
        st = d["result"].get("statistics") or {}
        if "shapiro_p_residuals" in st:
            out.append(_note("normality", p=st["shapiro_p_residuals"]))
        if "levene_p" in st:
            out.append(_note("variances", p=st["levene_p"], method=d["method"]))
        if "n_abs_std_residual_gt_2" in st and d["role"] == "main":
            out.append(_note("std_residuals", n=st["n_abs_std_residual_gt_2"]))
        if d["method"] == "regression_diagnostics":
            out.append(_note("influence", outliers=st.get("n_outlier"), influential=st.get("n_influential"),
                             cook=st.get("n_cook_d_gt_1")))
        if d["method"] == "regression_details" and "p_lack_of_fit" in st:
            out.append(_note("lack_of_fit", F=st.get("F_lack_of_fit"), p=st["p_lack_of_fit"]))
    return out


# --- Выводы --------------------------------------------------------------------------------------


def _conclusions(goal: str, done: list[dict], alpha: float) -> list[dict]:
    main = _main(done)
    if _errors(main):
        return [_note("refused")]
    if goal == "relate":
        return [_slope(main, alpha)]
    out = [_overall(done[0]["method"], main, alpha)]
    pairs = _main(done, "pairs")
    comparisons = (pairs or main)["parameters"].get("comparisons") or []
    letters = (pairs or main)["parameters"].get("letters")
    if comparisons:
        out.append(_note("pairs", significant=sum(1 for c in comparisons if _pair_significant(c, alpha)),
                         total=len(comparisons), letters=letters))
    return out


def _overall(method: str, res: dict, alpha: float) -> dict:
    st = res["statistics"]
    if method == "two_sample_t":
        stat = {"t": st["t"], "df": st["df"], "diff": st["mean_diff"], "ci": [st["ci_lower"], st["ci_upper"]]}
    elif method == "rcbd_anova":
        stat = {"F": st["F"], "df1": st["df_treatment"], "df2": st["df_resid"]}
    else:
        stat = {"F": st["F"], "df1": st["df_between"], "df2": st["df_within"]}
    p = res.get("p_value")
    if p is None:
        p = next((r.get("p") for r in res["parameters"].get("anova_table") or [] if r.get("term") == "Treatment"), None)
    return _note("differ" if p is not None and p < alpha else "no_difference", p=p, **stat)


def _pair_significant(row: dict, alpha: float) -> bool:
    p = row.get("p_adj", row.get("p_adjusted"))
    return bool(row.get("reject", row.get("significant", p is not None and p < alpha)))


def _slope(res: dict, alpha: float) -> dict:
    est = {e["name"]: e for e in res.get("estimates") or []}["slope"]
    st, p = res["statistics"], res["statistics"].get("slope_p")
    code = "no_slope" if p is None or p >= alpha else "slope_up" if est["value"] > 0 else "slope_down"
    return _note(code, slope=est["value"], ci=[est["ci_lower"], est["ci_upper"]], r2=st.get("r_squared"), p=p)


# --- Ограничения ---------------------------------------------------------------------------------


def _limitations(goal: str, done: list[dict], fired: list[dict], opts: dict) -> list[dict]:
    out = [*_df_notes(done), *_assumption_notes(done, opts["alpha"])]
    by_id = {s["id"]: s["message"]["params"] for s in fired}
    if "B2.4" in by_id and opts["comparisons"] != "control":
        out.append(_note("control_dunnett", control=by_id["B2.4"]["lv"]))
    if "B2.5" in by_id and by_id["B2.5"].get("variant") != "assigned":
        out.append(_note("ancova", c=by_id["B2.5"]["c"]))
    if goal == "relate":
        out += [_note("causality"), _note("extrapolation")]
    elif opts["context"] == "observation":
        out.append(_note("causality"))
    return out


def _residual_df(done: list[dict]) -> float | None:
    for d in done:
        st = d["result"].get("statistics") or {}
        for key in ("df_resid", "df_within"):
            if key in st and d["method"] != "welch_anova":
                return st[key]
        if d["method"] == "two_sample_t" and d["result"].get("n"):
            return d["result"]["n"] - 2
    return None


def _df_notes(done: list[dict]) -> list[dict]:
    """Мало остаточных df для оценки s² (правило 10–20, Welham стр. 245)."""
    df = _residual_df(done)
    if df is None or df >= GOOD_DF:
        return []
    return [_note("few_df" if df < MIN_DF else "low_df", df=df)]


def _assumption_notes(done: list[dict], alpha: float) -> list[dict]:
    notes = []
    for check in _checks(done):
        p = check["params"]
        if check["code"] == "normality" and p["p"] < alpha:
            notes.append(_note("normality_doubt", p=p["p"]))
        if check["code"] == "std_residuals" and p["n"]:
            notes.append(_note("outliers", n=p["n"]))
        if check["code"] == "influence" and (p.get("influential") or 0):
            notes.append(_note("influential", n=p["influential"]))
        if check["code"] == "lack_of_fit" and p["p"] < alpha:
            notes.append(_note("not_straight", p=p["p"]))
    return notes
