"""Автопилот: два фактора («сорт × доза») — главный вопрос здесь взаимодействие.

Второй фактор выбирает пользователь (решение 25.12.2026), карта лишь подсказывает кандидатов. Раскладка решает метод:

- сочетания без блоков: факторный ANOVA, при неравной повторности — неортогональный;
- каждое сочетание в каждом блоке раз: факторный ANOVA с блоками; один фактор на крупных делянках — split-plot;
- пропавшие делянки или несколько строк сочетания в блоке: смешанная модель с теми же блоками и делянками;
- по одной строке на сочетание без блоков: взаимодействие не проверить, второй фактор служит блоком;
- нет части сочетаний: анализ одного фактора и предупреждение.

Сравнения, взаимодействие и главные эффекты всегда даёт ``simple_effects`` с той же ошибкой, что у основного метода.
Набор выводов зависит от P взаимодействия, но таблицы обоих наборов есть в отчёте всегда.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from core import autopilot as ap
from core.autopilot import Step, _note
from core.validation.types import is_missing, parse_number


@dataclass(frozen=True)
class TwoWay:
    """Роли и число строк в ячейках (блок, A, B)."""

    value: str
    a: str
    b: str
    block: str | None
    whole: str | None
    cells: Counter

    @property
    def pairs(self) -> Counter:
        out: Counter = Counter()
        for (_, a, b), n in self.cells.items():
            out[a, b] += n
        return out

    @property
    def blocks(self) -> int:
        return len({c[0] for c in self.cells})

    @property
    def most(self) -> int:
        return max(self.cells.values(), default=0)

    @property
    def missing(self) -> int:
        """Сколько сочетаний A × B не встретилось ни разу."""
        return len({p[0] for p in self.pairs}) * len({p[1] for p in self.pairs}) - len(self.pairs)

    @property
    def gaps(self) -> int:
        """Сколько сочетаний не хватает в блоках."""
        return self.blocks * len(self.pairs) - len(self.cells)

    @property
    def columns(self) -> dict[str, str]:
        extra = {"block": self.block, "whole_plot": self.whole}
        return {"value": self.value, "factor_a": self.a, "factor_b": self.b, **{k: v for k, v in extra.items() if v}}


def two_way(table: Any, roles: dict, opts: dict, block: str | None) -> TwoWay:
    """Раскладка по строкам, где есть отклик и все роли; единственный блок и номер строки — не блоки."""
    value, a, b = roles["value"], roles["group"], opts["factor_b"]
    decimal = table.dialect.decimal
    columns = [table.column_values(c) for c in (value, a, b, *([block] if block else []))]
    rows = [[x.strip() for x in row[1:]] for row in zip(*columns)
            if not any(is_missing(x) for x in row) and parse_number(row[0], decimal) is not None]
    if block and len({r[2] for r in rows}) in (0, 1, len(rows)):
        block, rows = None, [r[:2] for r in rows]
    whole = opts.get("whole_plot") if block and opts.get("whole_plot") in (a, b) else None
    return TwoWay(value, a, b, block, whole, Counter((r[2] if block else "", r[0], r[1]) for r in rows))


# --- План ------------------------------------------------------------------------------------------


def main_step(lay: TwoWay) -> tuple[Step, list[dict]]:
    """Основной метод по раскладке и причина выбора."""
    base = {"value": lay.value, "factor_a": lay.a, "factor_b": lay.b}
    if not lay.block:
        even = len(set(lay.cells.values())) == 1
        method = "factorial_anova" if even else "unbalanced_anova"
        return Step(method, base, leaf=ap.LEAVES[method]), [_note("two_even" if even else "two_uneven")]
    if lay.gaps or lay.most > 1:
        strata = {"stratum_1": lay.block, **({"stratum_2": lay.whole} if lay.whole else {})}
        notes = [_note("cells_empty", n=lay.gaps)] if lay.gaps else []
        notes += [_note("cells_many", n=lay.most)] if lay.most > 1 else []
        params = {"cell_unit": "yes"} if lay.most > 1 else {}
        return Step("mixed_model", base | strata, params, leaf=ap.LEAVES["mixed_model"]), [*notes, _note("mixed")]
    if lay.whole:
        other = lay.b if lay.whole == lay.a else lay.a
        cols = {"value": lay.value, "factor_a": lay.whole, "factor_b": other, "block": lay.block}
        return Step("split_plot_anova", cols, leaf=ap.LEAVES["split_plot_anova"]), [_note("two_split")]
    return Step("factorial_anova", base | {"block": lay.block}, leaf=ap.LEAVES["factorial_anova"]), [_note("two_blocks")]


def run_two(table: Any, roles: dict, opts: dict, keep: list | None) -> dict:
    """Отчёт по двум факторам; раскладка уже проверена в ``fallback``."""
    found = ap.prepare(table, "compare", roles)
    lay = two_way(table, roles, opts, found["block"] if opts["use_block"] else None)
    main, why = main_step(lay)
    decisions = [_note("block_used", c=lay.block, source=found["block_source"]) if lay.block else _note("block_none"),
                 _note("two_levels", b=lay.b, ka=len({p[0] for p in lay.pairs}), kb=len({p[1] for p in lay.pairs})),
                 *([_note("two_whole", c=lay.whole)] if lay.whole else []), *why, _note("two_pairs")]
    steps = [main, Step("simple_effects", lay.columns, role="pairs", leaf=ap.LEAVES["simple_effects"])]
    done = [ap._execute(table, step, opts["alpha"], keep) for step in steps]
    fired = ap._fired(table, {"value": lay.value, "group": lay.a, "block": lay.block or ""})
    return {"goal": "compare", "options": opts, "steps": done, "decisions": decisions,
            "data": ap._data(table, lay.columns), "means": [], "checks": ap._checks(done),
            "conclusions": _conclusions(done, lay, opts["alpha"]),
            "limitations": _limitations(table, done, lay, fired, opts)}


def fallback(table: Any, roles: dict, opts: dict) -> dict | None:
    """Почему двух факторов не выйдет: нет части сочетаний или по одной строке на сочетание без блоков."""
    found = ap.prepare(table, "compare", roles)
    lay = two_way(table, roles, opts, found["block"] if opts["use_block"] else None)
    if lay.missing:
        return _note("two_missing", n=lay.missing, b=lay.b)
    return _note("two_single", b=lay.b) if not lay.block and lay.most <= 1 else None


# --- Выводы и ограничения -----------------------------------------------------------------------------


def _conclusions(done: list[dict], lay: TwoWay, alpha: float) -> list[dict]:
    """Взаимодействие; есть — сравнения A при каждом уровне B, нет — оба главных эффекта."""
    res = done[1]["result"]
    if ap._errors(done[0]["result"]) or ap._errors(res):
        return [_note("refused")]
    st, par = res["statistics"], res["parameters"]
    test = {"F": st["F_interaction"], "df1": st["df_interaction"], "df2": round(st["ddf_interaction"], 1), "p": st["p_interaction"]}
    names = {"a": lay.a, "b": lay.b}
    if test["p"] < alpha:
        return [_note("two_depends", **names, **test), *_by_level(par, lay, alpha)]
    return [_note("two_parallel", **names, **test), *(_main_effect(m, alpha) for m in par["margins"])]


def _by_level(par: dict, lay: TwoWay, alpha: float) -> list[dict]:
    """При каждом уровне B: сколько пар A различаются."""
    order = [m["level"] for m in par["margins"][1]["means"]]
    pairs = [c for c in par["comparisons"] if c["family"] == f"{lay.a} | {lay.b}"]
    out = []
    for level in order:
        here = [c for c in pairs if c["level"] == level]
        k = sum(ap._pair_significant(c, alpha) for c in here)
        out.append(_note("two_at_level" if k else "two_at_level_none", b=lay.b, at=level, k=k, m=len(here)))
    return out


def _main_effect(row: dict, alpha: float) -> dict:
    k = sum(ap._pair_significant(c, alpha) for c in row["comparisons"])
    return _note("two_main" if row["p"] < alpha else "two_main_none", c=row["factor"], F=row["F"], df1=row["df"],
                 df2=round(row["ddf"], 1), p=row["p"], k=k, m=len(row["comparisons"]))


def _limitations(table: Any, done: list[dict], lay: TwoWay, fired: list[dict], opts: dict) -> list[dict]:
    res = done[1]["result"]
    out = _few_df(res) + ap._assumption_notes(done, opts["alpha"])
    if lay.block and not lay.whole:
        out.append(_note("two_random"))
    others = [f for f in ap._free_factors(table, {"value": lay.value, "group": lay.a, "block": lay.block or ""}) if f != lay.b]
    if others and max(lay.cells.values()) > 1:
        out.append(_note("two_other", factors=", ".join(others)))
    if (control := ap._control(fired)) is not None:
        out.append(_note("control_two", control=control))
    return out + ([_note("causality")] if opts["context"] == "observation" else [])


def _few_df(res: dict) -> list[dict]:
    """Правило 10–20 df — по самой грубой из ошибок (у split-plot это ошибка крупных делянок)."""
    margins = res["parameters"].get("margins")
    if not margins:
        return []
    df = round(min([m["ddf"] for m in margins] + [res["statistics"]["ddf_interaction"]]), 1)
    return [] if df >= ap.GOOD_DF else [_note("few_df" if df < ap.MIN_DF else "low_df", df=df)]
