"""Общее для R-шаблонов (core/export_r.py, core/export_r_basic.py): номер прогона, сверки, запись значений."""

from __future__ import annotations

import math
from typing import Any

from core.export_r_texts import RT


class Ctx:
    """Номер прогона, тексты языка и пакеты R, которые понадобились шаблонам."""

    def __init__(self, k: int, lang: str) -> None:
        self.k, self.t, self.packages = k, RT[lang], set()
        self.prefix = ""  # отклик сводной таблицы: стоит перед названием каждой величины
        self.levels: dict[str, list[str]] = {}  # уровни категорий файла в порядке сайта

    def check(self, what: str, biostat: Any, r_expr: str, tol: float = 1e-6, note: str = "") -> str:
        note_arg = f", note = {_str(note)}" if note else ""
        return f"check({self.k}, {_str(self.prefix + what)}, {_num(biostat)}, {r_expr}, tol = {tol:g}{note_arg})"

    def check_p(self, what: str, biostat: Any, r_expr: str, tol: float = 1e-6, note: str = "") -> str:
        note_arg = f", note = {_str(note)}" if note else ""
        return f"check_p({self.k}, {_str(self.prefix + what)}, {_num(biostat)}, {r_expr}, tol = {tol:g}{note_arg})"


def _str(text: str) -> str:
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _num(value: Any) -> str:
    if value is None or math.isnan(float(value)):
        return "NA"
    return repr(float(value)) if math.isfinite(float(value)) else ("Inf" if value > 0 else "-Inf")


def _col(name: str) -> str:
    """Имя колонки в формуле R: в обратных кавычках."""
    return "`" + name.replace("`", "\\`") + "`"


def _vec(items: list[str]) -> str:
    return "c(" + ", ".join(_str(x) for x in items) + ")"


def _named(values: dict[str, Any]) -> str:
    """Именованный вектор R; пустые и неопределённые числа пропущены."""
    kept = {k: v for k, v in values.items() if v is not None and not math.isnan(float(v))}
    return "c(" + ", ".join(f"{_str(k)} = {_num(v)}" for k, v in kept.items()) + ")"


def _d(name: str) -> str:
    """Колонка таблицы d."""
    return f"d[[{_str(name)}]]"


def _side(params: dict) -> str:
    """Направление гипотезы словами R: «two.sided», а не «two-sided»."""
    return {"two-sided": "two.sided"}.get(params.get("alternative", "two-sided"), params.get("alternative"))


_LOGIT_TOP = {"logit": 1, "logit_pct": 100}


def _rescaled(y: str, kind: str, offset: float = 0.0) -> str:
    """Выражение R на шкале анализа: log, √, logit и преобразования x со сдвигом."""
    shifted = f"({y} + {float(offset)!r})" if offset else y
    if kind in _LOGIT_TOP:
        return f"log({shifted} / ({_LOGIT_TOP[kind]} - {y} + {float(offset)!r}))"
    return {"log10": f"log10({shifted})", "ln": f"log({shifted})", "sqrt": f"sqrt({shifted})", "square": f"{shifted}^2",
            "exp": f"exp({shifted})", "reciprocal": f"1 / {shifted}"}.get(kind, y)


def _vector(ctx: Ctx, what: str, values: dict, r: str, tol: float | dict[str, float] = 1e-6, p: bool = False) -> str:
    """Сверка именованного набора чисел одной строкой; tol — общий или свой для каждого имени."""
    if not any(v is not None and not math.isnan(float(v)) for v in values.values()):
        return ""  # все числа скрыты на сайте — сверять нечего
    bound = _named(tol) if isinstance(tol, dict) else f"{tol:g}"
    extra = (f", tol = {bound}" if tol != 1e-6 else "") + (", fun = check_p" if p else "")
    head = ctx.prefix + (f"{what}: " if what else "")
    return f"check_all({ctx.k}, {_str(head)}, {_named(values)}, {r}{extra})"
