"""Естественный порядок уровней факторов: N0 < N40 < N120, 5 < 10 < 20."""

from __future__ import annotations

import re

from core.numtext import plain_number

_CHUNKS = re.compile(r"(\d+(?:[.,]\d+)?)")


def natural_key(level: str) -> tuple:
    """Ключ естественного порядка: числовые метки — по значению и раньше
    текстовых; в остальных числа внутри метки сравниваются как числа."""
    text = str(level).strip()
    value = plain_number(text)
    if value is not None:
        return (0, value, text)
    parts = tuple((0, float(p.replace(",", ".")), "") if k % 2 else (1, 0.0, p.casefold())
                  for k, p in enumerate(_CHUNKS.split(text)) if p)
    return (1, parts, text)
