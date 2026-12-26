"""Одна группировка × много откликов: сводная таблица с поправкой на число откликов.

Каждый отклик считается уже сверенным методом сайта (ANOVA Уэлча, классический ANOVA,
Краскел–Уоллис, ANOVA с блоками); пакетный режим только собирает строки и поправляет P на
число откликов (Холм по умолчанию; Бонферрони; FDR Бенджамини–Хохберга). Со вторым фактором строки
собирает core/stats/batch_two.py.

Это не совместный анализ откликов: корреляции между откликами не учитываются (MANOVA —
отдельный метод).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from statsmodels.stats.multitest import multipletests

from core.numtext import split_names
from core.report.schema import Severity, StatResult
from core.stats.batch_two import two_factor_rows
from core.stats.block_layout import block_layout, mixed_columns

TESTS = {  # тест → (метод, модуль, вид вызова, метод букв или None)
    "welch": ("welch_anova", "core.stats.oneway", "many_groups", None),
    "f": ("one_way_anova", "core.stats.anova", "many_groups", "tukey_hsd"),
    "kw": ("kruskal_wallis", "core.stats.anova", "many_groups", None),
    "rcbd": ("rcbd_anova", "core.stats.blocking", "blocked", "mean_comparisons"),
    "mixed": ("mixed_model", "core.stats.mixed", "structured", None),  # с блоками, но раскладка отклика неполная
}
CORRECTIONS = {"holm": "holm", "bonferroni": "bonferroni", "fdr": "fdr_bh"}


def batch_group_comparison(table: Any, group: str, block: str | None = None, responses: str = "",
                           test: str = "welch", correction: str = "holm",
                           alpha: float = 0.05, grouping: str = "pairs", factor_b: str | None = None,
                           whole_plot: str | None = None) -> StatResult:
    """Сравнение групп по каждому отклику; P с поправкой, η² (ε² у Краскела–Уоллиса), буквы."""
    result = StatResult(method="batch_group_comparison")
    if test not in ("welch", "f", "kw") or correction not in CORRECTIONS or grouping not in ("pairs", "scott_knott"):
        raise ValueError("test ∈ welch, f, kw; correction ∈ holm, bonferroni, fdr; grouping ∈ pairs, scott_knott")
    names = _responses(table, responses, {group, block, factor_b, whole_plot})
    if not names:
        result.add_warning("batch_no_responses", "Нет числовых откликов для сравнения.", Severity.ERROR)
        return result
    if factor_b:
        return _two_factors(table, names, {"group": group, "factor_b": factor_b, "block": block, "whole_plot": whole_plot},
                            (test, correction, grouping), alpha, result)
    if whole_plot:
        result.add_warning("batch_whole_needs_b", "Крупные делянки учитываются только вместе со вторым фактором.", Severity.WARNING)
    key = "rcbd" if block else test
    sk = grouping == "scott_knott" and key in ("f", "rcbd")  # Скотт–Нотт берёт общий s² модели
    if grouping == "scott_knott" and not sk:
        result.add_warning("batch_sk_needs_f", "Скотт–Нотт опирается на общий s² модели: он доступен "
                           "для классического F и для блоков; буквы — по процедуре теста.", Severity.INFO)
    rows = [_row(table, name, group, block, _row_test(table, name, group, block, key), alpha, result, sk)
            for name in names]
    _adjust(rows, correction)
    rows.sort(key=lambda r: -(r["effect"] if r["effect"] is not None else -1))
    result.parameters.update({"rows": rows, "levels": _levels(table, names[0], group),
                              "test": key, "correction": correction, "alpha": alpha,
                              "grouping": "scott_knott" if sk else "pairs",
                              "group": group, "block": block})
    result.statistics.update({"n_responses": len(rows),
                              "n_significant_responses": sum(1 for r in rows if r["p_adj"] is not None
                                                             and r["p_adj"] < alpha)})
    result.n = max((r["n"] for r in rows if r["n"]), default=0)
    _notes(result, key, rows)
    return result


def _two_factors(table: Any, names: list[str], roles: dict, chosen: tuple[str, str, str], alpha: float,
                 result: StatResult) -> StatResult:
    """Второй фактор: тест один — F модели «A × B»; выбранные Краскел–Уоллис и Скотт–Нотт здесь не работают."""
    test, correction, grouping = chosen
    result.parameters.update({"correction": correction, "grouping": "pairs"})
    if test == "kw":
        result.add_warning("batch_two_needs_f", "Краскел–Уоллис не проверяет взаимодействие двух факторов: посчитан F.",
                           Severity.WARNING)
    if grouping == "scott_knott":
        result.add_warning("batch_two_pairs", "С двумя факторами буквы — по Тьюки, а не по Скотту–Нотту.", Severity.INFO)
    two_factor_rows(table, names, roles, CORRECTIONS[correction], alpha, result)
    return result


def _row_test(table: Any, name: str, group: str, block: str | None, key: str) -> str:
    """ANOVA с блоками — только при полной раскладке отклика; иначе смешанная модель с теми же блоками."""
    return "mixed" if key == "rcbd" and not block_layout(table, name, group, str(block)).complete else key


def _responses(table: Any, text: str, skip: set) -> list[str]:
    """Отклики через запятую или «;» (форма сайта — по строке на отклик: в имени бывает запятая);
    пусто — все числовые, кроме групп и блоков."""
    numeric = [p.name for p in table.profiles if p.detected_type.value == "numeric"]
    if not text.strip():
        return [n for n in numeric if n not in skip]
    asked = split_names(text, numeric)
    unknown = [x for x in asked if x not in numeric]
    if unknown:
        raise ValueError(f"Не числовые колонки: {', '.join(unknown)}")
    return [x for x in dict.fromkeys(asked) if x not in skip]


def _levels(table: Any, value: str, group: str) -> list[str]:
    return list(table.groups_by(value, group))


def _run(table: Any, method: str, module: str, kind: str, cols: dict, params: dict) -> dict:
    from core.runner import run_method

    return run_method(table, method, cols, params, module=module, kind=kind).to_dict()


def _row(table: Any, name: str, group: str, block: str | None, key: str, alpha: float,
         result: StatResult, sk: bool = False) -> dict:
    """Строка таблицы для одного отклика; отказ метода — пустые числа и заметка."""
    method, module, kind, letters_by = TESTS[key]
    cols = {"value": name, "group": group, **({"block": block} if block else {})}
    if key == "mixed":
        cols = mixed_columns(block_layout(table, name, group, str(block)), name, group, str(block))
    params = {} if key == "f" else {"alpha": alpha}  # буквы Уэлча и Данна — на том же α
    res = _run(table, method, module, kind, cols, params)
    means = {lv: float(np.mean(v)) for lv, v in table.groups_by(name, group).items()}
    if key == "mixed" and res["parameters"].get("factor_means"):  # с пустыми ячейками — средние модели
        means = {m["level"]: m["mean"] for m in res["parameters"]["factor_means"][0]["means"]}
    row = {"response": name, "test": key, **({"layered": "stratum_2" in cols} if key == "mixed" else {}), "means": means, "letters": None, "p_adj": None,
           **_numbers(key, res), "effect": None, "effect_kind": "epsilon2" if key == "kw" else "eta2"}
    if row["p"] is None:
        why = next((w for w in res["warnings"] if w["severity"] == "error"), None)
        result.add_warning(
            "batch_response_failed", f"«{name}»: метод не посчитал — строка пустая. {why['message'] if why else ''}".strip(),
            Severity.WARNING, params={**((why and why.get("params")) or {}), "response": name, "why": why["code"] if why else ""})
        return row
    row["effect"] = _effect(table, name, group, block, key, res)
    if sk and key != "mixed":  # группы Скотта–Нотта: те же «Сравнения средних», что у ручного режима
        sub = _run(table, "mean_comparisons", "core.stats.multcomp", "structured", cols,
                   {"procedure": "scott_knott", "alpha": alpha})
        row["letters"] = sub["parameters"].get("letters")
    elif letters_by:
        sub = _run(table, letters_by, "core.stats.multcomp" if key == "rcbd" else "core.stats.anova",
                   "structured" if key == "rcbd" else "many_groups", cols,
                   {"procedure": "tukey", "alpha": alpha} if key == "rcbd" else {"alpha": alpha})
        row["letters"] = sub["parameters"].get("letters")
    else:
        row["letters"] = res["parameters"].get("letters")
    return row


def _numbers(key: str, res: dict) -> dict:
    """Статистика, df и P основного теста отклика."""
    st, p = res.get("statistics") or {}, res.get("p_value")
    if key == "kw":
        return {"stat": st.get("H"), "df1": st.get("df"), "df2": None, "p": p, "n": res.get("n")}
    if key == "mixed":
        row = (res["parameters"].get("marginal") or [{}])[0]
        return {"stat": row.get("F"), "df1": row.get("df"), "df2": row.get("ddf"), "p": row.get("p"), "n": res.get("n")}
    if key == "rcbd":
        row = next((r for r in res["parameters"].get("anova_table") or [] if r.get("term") == "Treatment"), {})
        return {"stat": row.get("F"), "df1": row.get("df"), "df2": st.get("df_resid"), "p": row.get("p"),
                "n": res.get("n")}
    return {"stat": st.get("F"), "df1": st.get("df_between"), "df2": st.get("df_within"), "p": p,
            "n": res.get("n")}


def _effect(table: Any, name: str, group: str, block: str | None, key: str, res: dict) -> float | None:
    """η² = SS групп / SS общая (классический ANOVA; с блоками — из таблицы RCBD);
    у Краскела–Уоллиса ε² = H(n + 1)/(n² − 1) (Tomczak & Tomczak 2014)."""
    if key == "kw":
        n, h = res.get("n"), (res.get("statistics") or {}).get("H")
        return None if not n or h is None else float(h * (n + 1) / (n * n - 1))
    if key == "rcbd":
        rows = {r.get("term"): r for r in res["parameters"].get("anova_table") or []}
        total = sum(r.get("ss", 0.0) for t, r in rows.items() if t in ("Treatment", "Block", "Residual"))
        return float(rows["Treatment"]["ss"] / total) if total and "Treatment" in rows else None
    if key == "f":
        return res["statistics"].get("eta_squared")
    one_way = _run(table, "one_way_anova", "core.stats.anova", "many_groups", {"value": name, "group": group}, {})
    return one_way["statistics"].get("eta_squared")


def _adjust(rows: list[dict], correction: str) -> None:
    """P с поправкой на число откликов (только по посчитанным строкам)."""
    done = [r for r in rows if r["p"] is not None]
    if not done:
        return
    adjusted = multipletests([r["p"] for r in done], method=CORRECTIONS[correction])[1]
    for r, p in zip(done, adjusted):
        r["p_adj"] = float(p)


def _notes(result: StatResult, key: str, rows: list[dict]) -> None:
    m, mixed = len(rows), [r["response"] for r in rows if r["test"] == "mixed" and r["p"] is not None]
    if mixed:
        result.add_warning("batch_mixed_rows", "Раскладка «блок × вариант» неполная или в ячейке несколько строк — смешанная "
                           f"модель с теми же блоками: {', '.join(mixed)}.", Severity.INFO, params={"responses": ", ".join(mixed)})
    result.add_warning("batch_not_multivariate",
                       f"{m} отдельных тестов не заменяют совместного анализа откликов: корреляции"
                       " между откликами не учтены (MANOVA).", Severity.INFO, params={"m": m})
    if key == "kw":
        result.add_warning("batch_kw_dunn", "После Краскела–Уоллиса буквы — по тесту Данна (поправка Холма"
                           " на число пар), размер эффекта — ε².", Severity.INFO)
