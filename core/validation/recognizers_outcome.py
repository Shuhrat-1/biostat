"""Правила итога (этап 4 карты «Что дальше»): читают результат метода, а не данные.

Анализ — цепочка этапов с точками решения: данные → допущения → основной метод →
что дальше. Шаг после метода зависит от его итога (двухшаговая схема Фишера:
сначала общий F, потом сравнения). Правила итога модель заново не подгоняют —
они читают словарь результата (`Context.result`: method, p_value, statistics,
parameters), который карта передаёт третьим вызовом распознавания.

Партия 1 — ANOVA и регрессия (O.1–O.4), партия 2 — факторный ANOVA и GLM (O.5–O.6),
партия 3 — две группы, пары и устойчивые тесты нескольких групп (O.7–O.9).
Этап 4 только продолжает анализ; смена основного теста после результата
отмечается в журнале анализа (web/src/journal.ts), а не здесь.
"""

from __future__ import annotations

from itertools import combinations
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


# --- Партия 2: факторный ANOVA и GLM --------------------------------------------------


def _interactions(res: dict[str, Any]) -> list[tuple[tuple[str, ...], float]]:
    """Взаимодействия факторов с их P; имя члена — факторы через точку (как в anova_table).

    Члены ищутся по комбинациям факторов, а не разбором имени: в имени колонки бывает точка.
    """
    params = res.get("parameters") or {}
    factors = [str(f) for f in params.get("factors") or []]
    rows = {r.get("term"): r.get("p") for r in params.get("anova_table") or []
            if r.get("stratum") != "block"}
    out = []
    for size in range(2, len(factors) + 1):
        for combo in combinations(factors, size):
            p = rows.get(".".join(combo))
            if isinstance(p, (int, float)):
                out.append((combo, float(p)))
    return out


def _has_block(res: dict[str, Any]) -> bool:
    return any(r.get("stratum") == "block" for r in (res.get("parameters") or {}).get(
        "anova_table") or [])


@rule("O.5", "B2", "after_factorial", STRONG, "кн. стр. 166–167; предл.: Witte гл. 18.9",
      cls=OUTCOME)
def factorial_interaction(ctx: Context) -> Signal | None:
    """Взаимодействие значимо — главные эффекты по отдельности отклик не описывают.

    Старший значимый член (при равном порядке — с меньшим P). Метод простых эффектов —
    для двух факторов без блока; с блоком или третьим фактором — таблица средних члена.
    """
    res = _result(ctx, ("factorial_anova",))
    if not res:
        return None
    alpha = _alpha(res)
    sig = [(combo, p) for combo, p in _interactions(res) if p < alpha]
    if not sig:
        return None
    combo, p = max(sig, key=lambda item: (len(item[0]), -item[1]))
    params = {"term": " × ".join(combo), "p": _p_text(p)}
    if len((res.get("parameters") or {}).get("factors") or []) > 2:
        return Signal("Взаимодействие {term} значимо (P {p}): эффект фактора зависит от уровня "
                      "другого — описывайте таблицей средних {term} (в результате, с SED и LSD); "
                      "метод простых эффектов берёт только два фактора.",
                      {**params, "variant": "table"}, strength=HINT)
    if _has_block(res):
        return Signal("Взаимодействие {term} значимо (P {p}): эффект одного фактора зависит от "
                      "уровня другого — таблица средних {term} в результате учитывает блоки; "
                      "метод простых эффектов блок не учитывает (ошибка будет больше).",
                      {**params, "variant": "pair_blocks"}, strength=HINT)
    return Signal("Взаимодействие {term} значимо (P {p}): эффект одного фактора зависит от "
                  "уровня другого, главные эффекты по отдельности его не описывают — следующий "
                  "шаг: простые эффекты (каждый фактор при каждом уровне другого).",
                  {**params, "variant": "pair"})


@rule("O.6", "G", "after_glm", HINT, "кн. стр. 488–493, 512", cls=OUTCOME,
      supersedes=("G.1",))
def glm_overdispersed(ctx: Context) -> Signal | None:
    """φ оценён по данным (сверхдисперсия) — тесты уже по F; если разброс от неучтённой
    структуры — модель, которая её описывает (GLMM; для счётов — отрицательная биномиальная)."""
    res = _result(ctx, ("glm_analysis",))
    if not res:
        return None
    params = res.get("parameters") or {}
    if params.get("distribution") not in ("binomial", "poisson"):
        return None  # у непрерывного отклика φ — масштаб, а не сверхдисперсия
    disp = params.get("final_dispersion") or params.get("dispersion") or {}
    p, phi = disp.get("p_overdispersion"), disp.get("phi")
    if not disp.get("estimated") or not isinstance(p, (int, float)) or p >= _alpha(res):
        return None
    values = {"phi": f"{phi:.2f}", "p": _p_text(p)}
    if params.get("distribution") == "poisson":
        return Signal("Сверхдисперсия: φ = {phi} (P {p}) — тесты уже по F, SE умножены на √φ. "
                      "Если разброс от неучтённой структуры (делянки, повторные учёты) или φ "
                      "велико — отрицательная биномиальная модель или GLMM.",
                      {**values, "variant": "poisson"})
    return Signal("Сверхдисперсия: φ = {phi} (P {p}) — тесты уже по F, SE умножены на √φ. "
                  "Если разброс от неучтённой структуры (делянки, повторные учёты) — GLMM со "
                  "случайным эффектом.", {**values, "variant": "binomial"})


# --- Партия 3: две группы, пары, устойчивые тесты -------------------------------------


def _not_significant(ctx: Context, methods: tuple[str, ...]) -> str | None:
    """P итога ≥ α — текст P для сообщения, иначе None."""
    res = _result(ctx, methods)
    p = res.get("p_value") if res else None
    return _p_text(p) if isinstance(p, (int, float)) and p >= _alpha(res) else None


@rule("O.7", "B4", "after_two_ns", HINT, "кн. стр. 253–254", cls=OUTCOME)
def two_groups_not_significant(ctx: Context) -> Signal | None:
    """Две группы, различие не значимо — это не доказательство равенства (как O.2)."""
    p = _not_significant(ctx, ("two_sample_t", "mann_whitney"))
    if p is None:
        return None
    return Signal("Различие не значимо (P {p}): это не доказывает, что группы одинаковы, —"
                  " проверьте эквивалентность с границей, заданной заранее, или хватало ли"
                  " повторностей.", {"p": p})


@rule("O.8", "B0", "after_paired_ns", HINT, "кн. стр. 253–254", cls=OUTCOME)
def pairs_not_significant(ctx: Context) -> Signal | None:
    """Пары, различие не значимо: метода эквивалентности для пар нет — по ДИ разности."""
    p = _not_significant(ctx, ("paired_t", "wilcoxon"))
    if p is None:
        return None
    return Signal("Различие не значимо (P {p}): это не доказывает равенства. Задайте заранее"
                  " границу c: если весь ДИ разности в результате лежит в (−c; c), различие"
                  " практически не важно (95-% ДИ строже, чем 90-% у теста эквивалентности).",
                  {"p": p})


@rule("O.9", "B4", "after_robust", HINT, "кн. стр. 113–126; предл.: Games & Howell 1976",
      cls=OUTCOME)
def robust_significant(ctx: Context) -> Signal | None:
    """Уэлч или Краскел–Уоллис значимы: сравнения B5 (общая MS_W, t) сюда не подходят."""
    res = _result(ctx, ("welch_anova", "kruskal_wallis"))
    p = res.get("p_value") if res else None
    if not isinstance(p, (int, float)) or p >= _alpha(res):
        return None
    if res["method"] == "welch_anova":
        return Signal("ANOVA Уэлча значим (P {p}): какие группы различаются — пары "
                      "Геймса–Хауэлла уже в результате; сравнения после ANOVA (Тьюки, Даннет)"
                      " опираются на общую дисперсию и после Уэлча не подходят.",
                      {"p": _p_text(p), "variant": "welch"})
    return Signal("Краскел–Уоллис значим (P {p}): ранговых попарных сравнений (Данн) здесь "
                  "нет, а сравнения после ANOVA считают по t на общей дисперсии. Если ранги "
                  "выбраны из-за асимметрии — сравнение на шкале log или √ и обычные "
                  "сравнения.", {"p": _p_text(p), "variant": "ranks"})
