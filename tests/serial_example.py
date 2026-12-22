"""Учебный набор BioStat «Урожай по годам»: одно поле, 40 лет, т/га, тренда в модели нет.

Ошибка каждого года держит 0.6 ошибки предыдущего, разброс 0.5 т/га. Ряд выбран из 60 имитированных:
обычная регрессия находит в нём тренд, которого нет (так бывает в каждом третьем ряду, tests/test_serial.py).
"""

from __future__ import annotations

import numpy as np

MEAN, SPREAD, RHO, YEARS = 4.2, 0.5, 0.6, range(1984, 2024)


def yearly_columns(seed: int = 12) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    e = [rng.normal()]
    for _ in YEARS[1:]:
        e.append(RHO * e[-1] + np.sqrt(1 - RHO ** 2) * rng.normal())
    return {"год": [str(y) for y in YEARS], "урожай": [f"{MEAN + SPREAD * v:.2f}" for v in e]}
