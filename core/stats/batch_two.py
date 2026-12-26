"""Два фактора × много откликов: сводная таблица «сорт × доза» по каждому отклику.

Отклик считает «Простые эффекты» (core/stats/simple_effects.py): та же ошибка по раскладке — внутри ячеек, остаток с
блоками, REML при пропавших или крупных делянках, — те же буквы и средние, что в форме для одного отклика.
Здесь только сборка и поправка P на число откликов. Вопросов три (A, B и A × B), и поправка идёт внутри каждого:
«у скольких откликов есть взаимодействие» — один набор из m проверок [BioStat].
"""

from __future__ import annotations

from typing import Any

from statsmodels.stats.multitest import multipletests

from core.report.schema import Severity, StatResult

_EFFECTS = ("a", "b", "ab")
_KEEP = ("alpha", "factors", "error", "cell_means")


def two_factor_rows(table: Any, names: list[str], roles: dict[str, str | None], method: str, alpha: float,
                    result: StatResult) -> None:
    """Строки откликов, поправка и заметки; roles — group, factor_b, block, whole_plot; method — для multipletests."""
    rows = [_row(table, name, roles, alpha, result) for name in names]
    _adjust(rows, method)
    result.parameters.update({"two_rows": rows, "test": "two", "alpha": alpha, **roles})
    done = [r for r in rows if r["effects"]]
    result.statistics.update({"n_responses": len(rows), **{f"n_significant_{e}": sum(
        r["effects"][e]["p_adj"] < alpha for r in done) for e in _EFFECTS}})
    result.n = max((r["n"] for r in rows), default=0)
    mixed = ", ".join(r["response"] for r in done if r["detail"]["parameters"]["error"] == "reml")
    if mixed and not roles["whole_plot"]:
        result.add_warning("batch_two_reml", f"Не все сочетания есть в каждом блоке ровно раз — смешанная модель: {mixed}.",
                           Severity.INFO, params={"responses": mixed})
    result.add_warning("batch_not_multivariate", f"{len(rows)} отдельных анализов не заменяют совместного: корреляции между "
                       "откликами не учтены (MANOVA).", Severity.INFO, params={"m": len(rows)})


def _row(table: Any, name: str, roles: dict[str, str | None], alpha: float, result: StatResult) -> dict:
    """Один отклик: F, df и P трёх проверок и таблицы для показа; отказ — пустая строка и заметка."""
    from core.runner import run_method

    columns = {"value": name, "factor_a": roles["group"], **{k: v for k, v in roles.items() if k != "group" and v}}
    res = run_method(table, "simple_effects", columns, {"alpha": alpha}, module="core.stats.simple_effects",
                     kind="structured").to_dict()
    st, par = res["statistics"], res["parameters"]
    row = {"response": name, "n": res["n"] or 0, "effects": None, "detail": None}
    if "margins" not in par:
        why = next((w for w in res["warnings"] if w["severity"] == "error"), {"message": "", "code": "", "params": {}})
        result.add_warning("batch_response_failed", f"«{name}»: метод не посчитал — строка пустая. {why['message']}".strip(),
                           Severity.WARNING, params={**(why.get("params") or {}), "response": name, "why": why["code"]})
        return row
    tests = [{"F": m["F"], "df1": m["df"], "df2": m["ddf"], "p": m["p"]} for m in par["margins"]]
    tests.append({"F": st["F_interaction"], "df1": st["df_interaction"], "df2": st["ddf_interaction"], "p": st["p_interaction"]})
    # пары уровней не хранятся: у 50 сортов их 1225 на отклик, а буквы уже в средних
    detail = {k: par[k] for k in _KEEP} | {"simple_effects": par["simple_effects"], "comparisons": [],
                                           "margins": [m | {"comparisons": []} for m in par["margins"]]}
    return row | {"effects": dict(zip(_EFFECTS, tests)), "detail": {"statistics": st, "parameters": detail}}


def _adjust(rows: list[dict], method: str) -> None:
    """P с поправкой на число откликов — отдельно для A, для B и для A × B."""
    done = [r["effects"] for r in rows if r["effects"]]
    if not done:
        return
    for effect in _EFFECTS:
        adjusted = multipletests([e[effect]["p"] for e in done], method=method)[1]
        for e, p in zip(done, adjusted):
            e[effect]["p_adj"] = float(p)
