"""Округление чисел на страницах: один и тот же текст на любом компьютере.

Коэффициент 0.11425 расчёт выдаёт как 0.11424999999999996 или 0.11425000000000007 —
зависит от сборки NumPy, и format() печатает 0.1142 или 0.1143. Поэтому число сначала
очищается от шума (12 значащих цифр), а половина последнего знака округляется от нуля,
как при счёте вручную и как toFixed() на сайте для точных половин.
"""

from __future__ import annotations

import math
import re
from decimal import ROUND_HALF_UP, Decimal

_FIXED = re.compile(r"\.(\d+)f$")
_CLEAN = ".12g"


def fixed(value: float, spec: str) -> str:
    """format(value, spec), в котором последний знак не зависит от шума в 16-й цифре."""
    clean = format(value, _CLEAN)
    digits = _FIXED.search(spec)
    if digits is None or not math.isfinite(value):
        return format(float(clean), spec)
    step = Decimal(1).scaleb(-int(digits.group(1)))
    return format(Decimal(clean).quantize(step, rounding=ROUND_HALF_UP), spec)
