"""Автопилот: цель и главные роли → методы по дереву, спутники, проверка, выводы, ограничения.

Исполнитель не угадывает вопрос: цель («сравнить группы», «найти связь») и роли задаёт
пользователь. Дальше — детерминированные правила (решение 20.12.2026):

- сравнение групп без блоков: Уэлч по умолчанию (t-тест Уэлча для 2 групп, ANOVA Уэлча
  с Геймсом–Хауэллом для ≥ 3); тесты допущений — диагностика, метод они не переключают;
- есть блок (роль или найден картой, B1.8 / B1.1): ANOVA с блоками и сравнения по модели
  с блоками — все пары (Тьюки), с контролем — Даннет, если так задано в плане;
- раскладка «блок × вариант» неровная (погибшая делянка, несколько строк в ячейке): смешанная
  модель (B1.9) — при полной раскладке она даёт те же числа, что ANOVA с блоками;
- второй фактор выбран пользователем: core/autopilot_two.py (взаимодействие, простые и главные эффекты);
- связь: простая регрессия, диагностика остатков и влияния; при повторах x (A2.1) —
  проверка неадекватности прямой;
- многомерные цели («сравнить по многим откликам», «найти структуру») — core/autopilot_mv.py;
- «время до события» — core/autopilot_survival.py, «проверить измерения» — core/autopilot_agreement.py.

Тексты не собираются здесь: шаги, развилки, проверки, выводы и ограничения — коды с
параметрами, сайт переводит их на язык интерфейса. Поэтому текст не расходится с числами.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.runner import run_method
from core.stats.block_layout import block_layout, mixed_columns
from core.validation import column_names as names
from core.validation import recognizers  # noqa: F401  (регистрация правил карты)
from core.validation.recognize import recognize

# Метод → (модуль ядра, вид вызова core/runner.py) — как у сайта (web/src/pyodide/bridge.ts).
METHODS: dict[str, tuple[str, str]] = {
    "two_sample_t": ("core.stats.hypothesis", "two_groups"),
    "one_way_anova": ("core.stats.anova", "many_groups"),
    "welch_anova": ("core.stats.oneway", "many_groups"),
    "rcbd_anova": ("core.stats.blocking", "blocked"),
    "mean_comparisons": ("core.stats.multcomp", "structured"),
    "mixed_model": ("core.stats.mixed", "structured"),
    "factorial_anova": ("core.stats.factorial", "structured"),
    "unbalanced_anova": ("core.stats.unbalanced", "structured"),
    "split_plot_anova": ("core.stats.designs", "structured"),
    "simple_effects": ("core.stats.simple_effects", "structured"),
    "simple_linear_regression": ("core.stats.regression", "xy"),
    "regression_details": ("core.stats.linear_regression", "xy"),
    "regression_diagnostics": ("core.stats.regression_checks", "xy"),
    "batch_group_comparison": ("core.stats.batch", "batch"),
    "manova": ("core.stats.manova", "batch"),
    "discriminant_analysis": ("core.stats.lda", "batch"),
    "principal_components": ("core.stats.pca", "multivariate"),
    "cluster_analysis": ("core.stats.cluster", "clusters"),
    "kaplan_meier": ("core.stats.survival", "categorical"),
    "cox_regression": ("core.stats.cox", "by_table"),
    "bland_altman": ("core.stats.bland_altman", "by_table"),
    "icc": ("core.stats.icc", "by_table"),
    "cohen_kappa": ("core.stats.kappa", "by_table"),
}
# Лист карты метода (decisionTree.json): сайт рисует путь от корня до него.
LEAVES = {"two_sample_t": "B4a.t", "welch_anova": "B4b.welch", "rcbd_anova": "B4b.rcbd",
          "mixed_model": "B1.mixed", "factorial_anova": "B2.factorial", "unbalanced_anova": "B2.unbalanced",
          "split_plot_anova": "B1.split", "simple_effects": "B2.simple",
          "simple_linear_regression": "A3.slr", "regression_details": "A3.details",
          "regression_diagnostics": "A4.diag", "batch_group_comparison": "R2.batch", "manova": "R2.manova",
          "discriminant_analysis": "R2.lda", "principal_components": "R2.pca", "cluster_analysis": "R2.cluster",
          "kaplan_meier": "R2.survival.km", "cox_regression": "R2.survival.cox", "bland_altman": "M.bland", "icc": "M.icc",
          "cohen_kappa": "M.kappa"}
_WITH_ALPHA = ("rcbd_anova", "mean_comparisons", "mixed_model", "factorial_anova", "unbalanced_anova", "split_plot_anova",
               "simple_effects")
MIN_DF, GOOD_DF = 10, 20  # правило 10–20 остаточных df (Welham, стр. 245, 521)
OUTLIER_Z = 3.0  # много откликов и строк: |ст. остаток| > 2 ждём у ~5 % — считаем только > 3
GOALS = ("compare", "relate", "mcompare", "structure", "survival", "agreement")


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
    if goal == "mcompare":
        from core.autopilot_mv import prepare_mv

        return prepare_mv(table, roles)
    if goal == "survival":
        from core.autopilot_survival import prepare_survival

        return prepare_survival(table, roles)
    if goal == "agreement":
        from core.autopilot_agreement import prepare_agreement

        return prepare_agreement(table)
    if goal != "compare" or not (roles.get("value") and roles.get("group")):
        return {"block": None, "block_source": None, "control": None, "levels": None, "factors": []}
    fired = _fired(table, {"value": roles["value"], "group": roles["group"]})
    block, source = roles.get("block"), "role" if roles.get("block") else None
    if not block:
        block, source = _found_block(fired, skip=roles.get("factor_b"))
    return {"block": block, "block_source": source, "block_named": bool(block) and names.is_block(block), "control": _control(fired),
            "levels": _levels(table, roles["group"]),
            "factors": _free_factors(table, {"value": roles["value"], "group": roles["group"], "block": block or ""})}


def _fired(table: Any, roles: dict[str, str]) -> list[dict]:
    return recognize(table, {k: v for k, v in roles.items() if v}, cls="structural")["fired"]


def _found_block(fired: list[dict], skip: str | None = None) -> tuple[str | None, str | None]:
    """Полные блоки по раскладке (B1.8: каждый вариант раз в каждом уровне) или по имени (B1.1), кроме skip."""
    fired = [sig for sig in fired if sig["message"]["params"].get("c") != skip or skip is None]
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
    layout = block_layout(table, value, group, block) if block else None
    if layout and layout.most <= 1 and not layout.shared:  # в каждом блоке одна строка: это номер, а не блок
        block = None
    decisions = [_note("block_used", c=block, source=found["block_source"]) if block
                 else _note("block_none"), _note("levels", k=found["levels"])]
    control = found["control"] if opts.get("comparisons") == "control" else None
    if block and layout and not layout.complete:
        decisions += _mixed_notes(layout)
        return [Step("mixed_model", mixed_columns(layout, value, group, block), leaf=LEAVES["mixed_model"])], decisions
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


def _mixed_notes(layout: Any) -> list[dict]:
    """Почему не ANOVA с блоками: пустые ячейки, несколько строк в ячейке — и чем это заменено."""
    notes = [_note("cells_empty", n=layout.empty)] if layout.empty else []
    if layout.most > 1:
        notes.append(_note("cells_many", n=layout.most))
    return [*notes, _note("mixed"), _note("pairs_mixed")]


def _pairs_step(cols: dict, control: str | None, decisions: list[dict]) -> Step:
    if control:
        decisions.append(_note("pairs_dunnett", control=control))
        return Step("mean_comparisons", cols, {"procedure": "dunnett", "control": control}, "pairs", "B5.dunnett")
    decisions.append(_note("pairs_tukey"))
    return Step("mean_comparisons", cols, {"procedure": "tukey"}, "pairs", "B5.mc_tukey")


def responses_of(roles: dict, opts: dict) -> list[str]:
    """Отклик роли и выбранные «ещё отклики», без повторов и без колонок групп и блоков."""
    skip = {roles.get("group"), roles.get("block")}
    out = [roles["value"], *(opts.get("responses") or [])]
    return [r for i, r in enumerate(out) if r and r not in skip and r not in out[:i]]


def plan_batch(table: Any, roles: dict, opts: dict) -> tuple[list[Step], list[dict]]:
    """Много откликов: сводная таблица (Уэлч или ANOVA с блоками, Холм) и прогон проверки на отклик."""
    found = prepare(table, "compare", roles)
    responses, group = responses_of(roles, opts), roles["group"]
    block = found["block"] if opts.get("use_block", True) else None
    decisions = [_note("block_used", c=block, source=found["block_source"]) if block
                 else _note("block_none"), _note("levels", k=found["levels"]),
                 _note("batch_rcbd" if block else "batch_welch", m=len(responses)),
                 _note("batch_holm", m=len(responses))]
    cols = {"group": group, **({"block": block} if block else {})}
    params = {"responses": "\n".join(responses), "test": "welch",  # с блоком ядро берёт ANOVA с блоками
              "correction": "holm", "alpha": opts["alpha"]}
    steps = [Step("batch_group_comparison", cols, params, leaf=LEAVES["batch_group_comparison"])]
    if not block:
        return steps + [Step("one_way_anova", {"value": r, **cols}, role="diagnostics") for r in responses], decisions
    layouts = {r: block_layout(table, r, group, block) for r in responses}
    irregular = [r for r, lay in layouts.items() if not lay.complete]
    if irregular:
        decisions.append(_note("batch_mixed", responses=", ".join(irregular)))
    steps += [Step("mixed_model", mixed_columns(lay, r, group, block), role="diagnostics") if r in irregular
              else Step("rcbd_anova", {"value": r, **cols}, role="diagnostics") for r, lay in layouts.items()]
    return steps, decisions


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
    if goal in ("mcompare", "structure"):
        from core.autopilot_mv import run_mv

        return run_mv(table, goal, roles, opts, keep)
    if goal == "survival":
        from core.autopilot_survival import run_survival

        return run_survival(table, roles, opts, keep)
    if goal == "agreement":
        from core.autopilot_agreement import run_agreement

        return run_agreement(table, opts, keep)
    reason = None
    if goal == "compare" and opts.get("factor_b"):
        from core.autopilot_two import fallback, run_two

        roles = roles | {"factor_b": opts["factor_b"]}
        reason = fallback(table, roles, opts)
        if reason is None:
            from core.autopilot_batch_two import run_batch_two

            many = [r for r in responses_of(roles, opts) if r != opts["factor_b"]]
            return (run_batch_two if len(many) > 1 else run_two)(table, roles, opts, keep)
        if reason["code"] == "two_single":  # второй фактор — блок: его разброс уходит из ошибки
            roles = roles | {"block": opts["factor_b"]}
            opts = opts | {"use_block": True}
    if goal == "compare" and len(responses_of(roles, opts)) > 1:
        report = _run_batch(table, roles, opts, keep)
        extra = {"decisions": [reason] if reason else [], "limitations": _not_adjusted(reason, roles)}
        return report | {k: notes + report[k] for k, notes in extra.items()}
    steps, decisions = plan_compare(table, roles, opts) if goal == "compare" else plan_relate(table, roles)
    done = [_execute(table, step, opts["alpha"], keep) for step in steps]
    fired = _fired(table, _plain_roles(steps[0].columns))
    factors = _free_factors(table, _plain_roles(steps[0].columns)) if goal == "compare" else []
    return {"goal": goal, "options": opts, "steps": done, "decisions": [reason, *decisions] if reason else decisions,
            "data": _data(table, steps[0].columns), "means": _means(table, steps[0].columns, done),
            "checks": _checks(done), "conclusions": _conclusions(goal, done, opts["alpha"]),
            "limitations": [*_not_adjusted(reason, roles), *_limitations(goal, done, fired, opts, factors)]}


def _not_adjusted(reason: dict | None, roles: dict) -> list[dict]:
    """Нет части сочетаний: у групп разный набор уровней второго фактора, и их средние различает и он."""
    if not reason or reason["code"] != "two_missing":
        return []
    return [_note("two_unadjusted", a=roles["group"], b=reason["params"]["b"])]


def _plain_roles(columns: dict[str, str]) -> dict[str, str]:
    """Роли смешанной модели → «группа» и «блок», как их знают правила карты."""
    if "factor_a" not in columns:
        return columns
    return {"value": columns["value"], "group": columns["factor_a"], "block": columns["stratum_1"]}


def _free_factors(table: Any, roles: dict[str, str]) -> list[str]:
    """Колонки, полностью скрещённые с группами (год, доза): другие факторы того же опыта."""
    from core.validation.recognizers import free_factors

    return free_factors(table, roles)


def _run_batch(table: Any, roles: dict, opts: dict, keep: list | None) -> dict:
    """Отчёт по многим откликам: сводная таблица, проверка по каждому отклику, выводы, ограничения."""
    steps, decisions = plan_batch(table, roles, opts)
    done = [_execute(table, step, opts["alpha"], keep) for step in steps]
    responses = responses_of(roles, opts)
    checks = [_response_check(table, d) for d in done[1:]]
    fired = _fired(table, {"value": roles["value"], **steps[0].columns})
    return {"goal": "compare", "options": opts | {"responses": responses}, "steps": done,
            "decisions": decisions, "data": _data(table, {**steps[0].columns, **{r: r for r in responses}}),
            "means": [], "checks": checks, "conclusions": _batch_conclusions(done[0]["result"], opts["alpha"]),
            "limitations": _batch_limitations(done, checks, fired, opts)}


def _response_check(table: Any, step: dict) -> dict:
    """Отклик: P Шапиро остатков, P Левене, число |ст. остаток| > 3 — диагностика, метод не меняется."""
    from scipy import stats

    from core.stats.hypothesis import levene_p_value

    cols, res = _plain_roles(step["columns"]), step["result"]
    groups = [np.asarray(v, dtype=float) for v in table.groups_by(cols["value"], cols["group"]).values()]
    plots = (res.get("parameters") or {}).get("plots") or {}
    if "std_residuals" in plots:  # с блоками: остатки аддитивной модели из rcbd_anova
        resid = np.asarray(plots["residual_vs_fitted"]["residuals"], dtype=float)
        z = np.asarray(plots["std_residuals"], dtype=float)
    elif step["method"] == "mixed_model" and plots:
        resid, z = _mixed_residuals(res)
    else:
        resid = np.concatenate([g - g.mean() for g in groups])
        sd = (res.get("statistics") or {}).get("pooled_sd")
        z = resid / sd if sd else np.zeros_like(resid)
    st = res.get("statistics") or {}
    normal = st.get("shapiro_p_residuals")
    if normal is None and 3 <= resid.size <= 5000:
        normal = float(stats.shapiro(resid).pvalue)
    return _note("response_check", response=cols["value"], normality=normal,
                 variances=levene_p_value(*groups), outliers=int(np.sum(np.abs(z) > OUTLIER_Z)),
                 failed=_errors(res))


def _mixed_residuals(res: dict) -> tuple[np.ndarray, np.ndarray]:
    """Остатки смешанной модели (за вычетом случайных эффектов) и они же в долях σ остатка."""
    resid = np.asarray(res["parameters"]["plots"]["residuals"], dtype=float)
    sigma2 = res["statistics"]["sigma2_Residual"]
    return resid, resid / np.sqrt(sigma2) if sigma2 > 0 else np.zeros_like(resid)


def _batch_conclusions(res: dict, alpha: float) -> list[dict]:
    """Сколько откликов различаются после поправки; сильнейшие и слабейшие по η²."""
    rows = [r for r in (res.get("parameters") or {}).get("rows") or [] if r.get("p_adj") is not None]
    if not rows:
        return [_note("refused")]
    k, m = sum(r["p_adj"] < alpha for r in rows), len(rows)
    code = "batch_all" if k == m else "batch_none" if k == 0 else "batch_some"
    out = [_note(code, k=k, m=m, correction=res["parameters"].get("correction"))]
    ranked = [r for r in rows if r.get("effect") is not None]
    if len(ranked) >= 3:
        out.append(_note("batch_strongest", top=", ".join(f"{r['response']} ({r['effect']:.2f})" for r in ranked[:3]),
                         weak=", ".join(f"{r['response']} ({r['effect']:.2f})" for r in ranked[-2:]),
                         kind=ranked[0]["effect_kind"]))
    return out


def _doubts(checks: list[dict], alpha: float, blocks: bool) -> list[dict]:
    """Отклики с сомнением в нормальности и с выбросами; blocks — Краскел–Уоллис вместо метода не предлагается."""
    params, out = [c["params"] for c in checks], []
    doubt = [p["response"] for p in params if (p["normality"] or 1) < alpha]
    if doubt:
        out.append(_note("normality_many", k=len(doubt), m=len(checks), responses=", ".join(doubt), blocks=blocks))
    outl = [f"{p['response']} ({p['outliers']})" for p in params if p["outliers"]]
    return out + ([_note("outliers_many", responses=", ".join(outl))] if outl else [])


def _batch_limitations(done: list[dict], checks: list[dict], fired: list[dict], opts: dict) -> list[dict]:
    """Не совместный анализ; сомнения в нормальности и выбросы по откликам; Даннета в таблице нет."""
    out = [*_df_notes(done[1:]), _note("not_multivariate", m=len(checks)),
           *_doubts(checks, opts["alpha"], blocks=bool(done[0]["columns"].get("block")))]
    control = next((s["message"]["params"]["lv"] for s in fired if s["id"] == "B2.4"), None)
    if control and opts["comparisons"] == "control":
        out.append(_note("control_batch", control=control))
    elif control:
        out.append(_note("control_dunnett", control=control))
    if opts["context"] == "observation":
        out.append(_note("causality"))
    return out


def _execute(table: Any, step: Step, alpha: float, keep: list | None) -> dict:
    module, kind = METHODS[step.method]
    params = dict(step.params)
    if step.method in _WITH_ALPHA:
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
    columns = _plain_roles(columns)
    if "group" not in columns:
        return []
    source = _main(done, "pairs") or _main(done) or {}
    letters = (source.get("parameters") or {}).get("letters") or {}
    par = source.get("parameters") or {}
    model = {m["level"]: m for m in par.get("means") or (par.get("factor_means") or [{}])[0].get("means") or []}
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
        if d["method"] == "mixed_model" and "sigma2_Residual" in st:
            out += _mixed_checks(d["result"])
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


def _mixed_checks(res: dict) -> list[dict]:
    from scipy import stats

    resid, z = _mixed_residuals(res)
    normal = [_note("normality", p=float(stats.shapiro(resid).pvalue))] if 3 <= resid.size <= 5000 and np.ptp(resid) > 0 else []
    return [*normal, _note("std_residuals", n=int(np.sum(np.abs(z) > 2)))]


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
    elif method == "mixed_model":
        row = res["parameters"]["marginal"][0]
        return _note("differ" if row["p"] < alpha else "no_difference", p=row["p"], F=row["F"], df1=row["df"],
                     df2=round(row["ddf"], 1))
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


def _limitations(goal: str, done: list[dict], fired: list[dict], opts: dict, factors: list[str]) -> list[dict]:
    out = [*_df_notes(done), *_assumption_notes(done, opts["alpha"])]
    by_id = {s["id"]: s["message"]["params"] for s in fired}
    if "B2.4" in by_id and done[0]["method"] == "mixed_model":
        out.append(_note("control_mixed", control=by_id["B2.4"]["lv"]))
    elif "B2.4" in by_id and opts["comparisons"] != "control":
        out.append(_note("control_dunnett", control=by_id["B2.4"]["lv"]))
    if factors:
        out.append(_note("other_factors", factors=", ".join(factors), first=factors[0]))
    if "B2.5" in by_id and by_id["B2.5"].get("variant") != "assigned" and by_id["B2.5"]["c"] not in [*factors, opts.get("factor_b")]:
        out.append(_note("ancova", c=by_id["B2.5"]["c"]))
    if goal == "relate":
        out += [_note("causality"), _note("extrapolation")]
    elif opts["context"] == "observation":
        out.append(_note("causality"))
    return out


def _residual_df(done: list[dict]) -> float | None:
    for d in done:
        if d["method"] == "mixed_model" and d["result"]["parameters"].get("marginal"):
            ddf = d["result"]["parameters"]["marginal"][0]["ddf"]
            return None if ddf is None else round(ddf, 1)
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
