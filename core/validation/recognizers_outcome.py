"""Правила итога (этап 4 карты «Что дальше»): читают результат метода, а не данные.

Анализ — цепочка этапов с точками решения: данные → допущения → основной метод →
что дальше. Шаг после метода зависит от его итога (двухшаговая схема Фишера:
сначала общий F, потом сравнения). Правила итога модель заново не подгоняют —
они читают словарь результата (`Context.result`: method, p_value, statistics,
parameters), который карта передаёт третьим вызовом распознавания.

Этап 4 только продолжает анализ; смена основного теста после результата
отмечается в журнале анализа (web/src/journal.ts), а не здесь.
"""

from __future__ import annotations

from typing import Any

from core.validation import column_names as names
from core.validation.recognize import HINT, OUTCOME, STRONG, Context, Signal, rule

_ANOVA = ("one_way_anova", "rcbd_anova")
_SELECTION = ("stepwise_selection", "regression_subsets")
_MAX_SUBSET_X = 12  # как A1.5: больше 12 x — перебор всех подмножеств тяжёл


def _result(ctx: Context, methods: tuple[str, ...]) -> dict[str, Any] | None:
    """Результат одного из методов — и только если он посчитан для открытого метода."""
    res = ctx.result
    if not res or res.get("method") not in methods or res.get("method") != ctx.method:
        return None
    return res


def _alpha(res: dict[str, Any]) -> float:
    a = (res.get("parameters") or {}).get("alpha")
    return a if isinstance(a, (int, float)) and 0 < a < 1 else 0.05


def _p_text(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def _has_control(ctx: Context) -> bool:
    """У фактора есть уровень-контроль по словарю (как B2.4)."""
    factor = ctx.factor
    return bool(factor) and any(names.is_control(level) for level in ctx.labels(factor))


@rule("O.1", "B5", "after_anova", STRONG, "кн. стр. 198–199", cls=OUTCOME)
def anova_significant(ctx: Context) -> Signal | None:
    """F значим — следующий шаг: какие варианты различаются (сравнения B5)."""
    res = _result(ctx, _ANOVA)
    p = res.get("p_value") if res else None
    if not isinstance(p, (int, float)) or p >= _alpha(res):
        return None
    blocks, control, params = res["method"] == "rcbd_anova", _has_control(ctx), {"p": _p_text(p)}
    if blocks and control:
        return Signal("F значим (P {p}): средние различаются — следующий шаг: какие варианты "
                      "различаются (все пары с блоками — Тьюки; есть контроль — сравнения с ним, "
                      "Даннет).", {**params, "variant": "blocks_control"})
    if blocks:
        return Signal("F значим (P {p}): средние различаются — следующий шаг: какие варианты "
                      "различаются (все пары с блоками — Тьюки).", {**params, "variant": "blocks"})
    if control:
        return Signal("F значим (P {p}): средние различаются — следующий шаг: какие варианты "
                      "различаются (все пары — Тьюки; есть контроль — сравнения с ним, Даннет).",
                      {**params, "variant": "pairs_control"})
    return Signal("F значим (P {p}): средние различаются — следующий шаг: какие варианты "
                  "различаются (все пары — Тьюки).", {**params, "variant": "pairs"})


@rule("O.2", "B5", "after_anova_ns", HINT, "кн. стр. 253–254", cls=OUTCOME)
def anova_not_significant(ctx: Context) -> Signal | None:
    """F не значим — различий не видно, но это не доказывает их отсутствия."""
    res = _result(ctx, _ANOVA)
    p = res.get("p_value") if res else None
    if not isinstance(p, (int, float)) or p < _alpha(res):
        return None
    return Signal("F не значим (P {p}): различий не видно, но это не доказывает их отсутствия —"
                  " проверьте эквивалентность или хватает ли повторностей.", {"p": _p_text(p)})


@rule("O.3", "A1", "after_regression", HINT, "кн. стр. 365–370", cls=OUTCOME)
def regression_many_weak(ctx: Context) -> Signal | None:
    """Модель значима, но несколько x не значимы — модель можно сократить (подсказка)."""
    res = _result(ctx, ("multiple_regression",))
    if not res:
        return None
    alpha = _alpha(res)
    p_model = (res.get("statistics") or {}).get("p_model")
    marginal = (res.get("parameters") or {}).get("marginal") or []
    weak = [r for r in marginal if isinstance(r.get("p"), (int, float)) and r["p"] > alpha]
    if not isinstance(p_model, (int, float)) or p_model >= alpha or len(weak) < 2:
        return None
    counts = {"k": len(weak), "q": len(marginal)}
    if len(marginal) > _MAX_SUBSET_X:
        return Signal("Модель значима, но у {k} из {q} x маргинальный P > α: модель можно "
                      "сократить — пошаговый отбор или частный F группы x («Сравнить с "
                      "подмоделью»).", {**counts, "variant": "stepwise"})
    return Signal("Модель значима, но у {k} из {q} x маргинальный P > α: модель можно сократить —"
                  " отбор переменных или частный F группы x («Сравнить с подмоделью»).",
                  {**counts, "variant": "subsets"})


@rule("O.4", "A1", "after_selection", HINT, "кн. стр. 357, 372", cls=OUTCOME)
def selection_done(ctx: Context) -> Signal | None:
    """Отбор оставил часть x — сравнить с полной моделью частным F, затем остатки."""
    res = _result(ctx, _SELECTION)
    if not res:
        return None
    params = res.get("parameters") or {}
    pool = params.get("variables") or []
    chosen = _chosen(res)
    if not chosen or len(chosen) >= len(pool):
        return None
    return Signal("Отбор оставил {x}: сравните с полной моделью — множественная регрессия,"
                  " «Сравнить с подмоделью» (подставляется из журнала); затем — остатки.",
                  {"x": ", ".join(chosen)})


def _chosen(res: dict[str, Any]) -> list[str]:
    """Итог отбора: пошаговый — selected; подмножества — лучшая модель по AIC."""
    params = res.get("parameters") or {}
    if res.get("method") == "stepwise_selection":
        return [str(x) for x in params.get("selected") or []]
    rows = [r for r in params.get("subsets") or [] if isinstance(r.get("aic"), (int, float))]
    best = min(rows, key=lambda r: r["aic"], default=None)
    return [str(x) for x in best["terms"]] if best else []
