"""Числа из текста: ячейки файла, поля формы и числовые метки уровней — одни правила на всё ядро.

Правило строгое: прочитать можно только то, что читается единственным образом. ``float()`` для этого
не годится: «1_2» (блок 1, делянка 2) он понимает как 12, «Inf» — как бесконечность. Группы тысяч —
только по три цифры: «1 200» — тысяча двести, а «1 5» — не число.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

_SPACES = " \u00a0\u202f\u2009"
_EXP = r"(?:[eE][-+]?[0-9]+)?"
_PLAIN = {".": re.compile(rf"[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+){_EXP}"),
          ",": re.compile(rf"[-+]?(?:[0-9]+,?[0-9]*|,[0-9]+){_EXP}")}
_THOUSANDS = {".": re.compile(rf"[-+]?[1-9][0-9]{{0,2}}(?:(?:[{_SPACES}][0-9]{{3}})+(?:\.[0-9]+)?|(?:,[0-9]{{3}})+\.[0-9]+)"),
              ",": re.compile(rf"[-+]?[1-9][0-9]{{0,2}}(?:[{_SPACES}.][0-9]{{3}})+(?:,[0-9]+)?")}
_DOT_THOUSANDS = re.compile(r"[-+]?[1-9][0-9]{0,2}(?:\.[0-9]{3})+")
_MINUS = re.compile(r"^[−–]\s*(?=[0-9.,])")
_HEAD = re.compile(rf"\s*([-+−–]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+){_EXP})")  # число в начале «0,5, B»
_FAST = re.compile(r"-?[0-9]{1,15}(?:\.[0-9]{1,15})?").fullmatch  # большинство ячеек: без лишних проверок


def parse_cell(text: str, decimal: str = ".") -> float | None:
    """Число ячейки при известном десятичном знаке файла; None — это не число."""
    if decimal == "." and _FAST(text):
        return float(text)
    text = _MINUS.sub("-", text.strip().strip('"').strip())
    if _PLAIN[decimal].fullmatch(text):
        value = float(text.replace(",", "."))
    elif _THOUSANDS[decimal].fullmatch(text):
        kept = "".join(ch for ch in text if ch not in _SPACES and ch != ("," if decimal == "." else "."))
        value = float(kept.replace(",", "."))
    else:
        return None
    return value if math.isfinite(value) else None


def dot_thousands(text: str) -> bool:
    """«1.234» в файле с десятичной запятой: прочитано как 1234."""
    return bool(_DOT_THOUSANDS.fullmatch(text.strip().strip('"').strip()))


def plain_number(text: object) -> float | None:
    """Число, записанное с точкой или с запятой; None — не число."""
    value = parse_cell(str(text), ".")
    return parse_cell(str(text), ",") if value is None else value


def to_floats(values: Iterable[object]) -> list[float]:
    """Числа колонки по местам; не число и пусто — NaN."""
    found = (plain_number(v) if v is not None else None for v in values)
    return [math.nan if v is None else v for v in found]


def parse_numbers(text: str) -> list[float]:
    """Список из поля формы: «3,5; 12», «3.5 12», «3.5, 12». Запятая внутри числа — десятичный знак."""
    text = text or ""
    out: list[float] = []
    for chunk in re.split(r"[;\n]", text):
        whole = plain_number(chunk) if ";" in text else None  # «100; 1 200»: пробел — разделитель тысяч
        parts = [chunk] if whole is not None else [p for p in (t.strip(",") for t in chunk.split()) if p]
        for part in parts:
            value = None if "." in part and "," in part else plain_number(part)
            if value is None:
                raise ValueError(f"Не удалось разобрать числа: {text!r}. Разделяйте их точкой с запятой: 3,5; 12")
            out.append(value)
    return out


def parse_assignments(text: str) -> list[tuple[str, float]]:
    """«A=0,5, B=-0.5; C=2» → пары (имя, число). Пары разделяет «;» или запятая, десятичная запятая допустима."""
    out: list[tuple[str, float]] = []
    for chunk in (c for c in re.split(r"[;\n]", text or "") if c.strip(" ,")):
        key, *rest = chunk.strip(" ,").split("=")
        if not rest:
            raise ValueError(f"Ожидалось имя=значение: {chunk.strip()!r}")
        for piece in rest[:-1]:
            value, following = _value_and_next(piece, chunk)
            out.append((key.strip(), value))
            key = following
        last = plain_number(rest[-1].strip(" ,"))
        if last is None or not key.strip():
            raise ValueError(f"Ожидалось имя=значение: {chunk.strip()!r}")
        out.append((key.strip(), last))
    return out


def _value_and_next(piece: str, chunk: str) -> tuple[float, str]:
    """«0,5, B» → (0.5, «B»); «1,40» → (1, «40»): после числа обязана идти запятая и следующее имя."""
    found = _HEAD.match(piece)
    for number in ((found[1], found[1].partition(",")[0]) if found else ()):
        value = plain_number(number)
        tail = re.fullmatch(r"\s*,\s*(.+)", piece[found.start(1) + len(number):], re.S)
        if value is not None and tail:
            return value, tail[1].strip()
    raise ValueError(f"Ожидалось имя=значение: {chunk.strip()!r}")


def split_names(text: str, known: Iterable[str], separators: str = ",;") -> list[str]:
    """Имена колонок из поля формы: по строке на имя (чипы сайта) или через запятую и «;».

    «азот, кг/га, вода» — две колонки, если в файле есть «азот, кг/га»: из кусков собирается самое длинное
    известное имя. Незнакомый кусок возвращается как есть — отказ с его именем даёт вызывающий.
    """
    names, out = {n.strip(): n for n in known}, []
    for line in (text or "").split("\n"):
        cuts = [-1, *(i for i, ch in enumerate(line) if ch in separators), len(line)]
        at = 0
        while at < len(cuts) - 1:
            end = next((e for e in range(len(cuts) - 1, at, -1) if line[cuts[at] + 1:cuts[e]].strip() in names), at + 1)
            piece = line[cuts[at] + 1:cuts[end]].strip()
            out += [names.get(piece, piece)] if piece else []
            at = end
    return out
