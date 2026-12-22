"""Учебный набор BioStat «Цветение яблони»: 30 лет, день начала цветения (день года).

Имитация: цветение сдвигается на 0.3 дня в год раньше, разброс 4 дня; одна весна холодная — на две недели позже.
"""

from __future__ import annotations

import numpy as np


def bloom_columns(seed: int = 98, n: int = 30) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    year = np.arange(1995, 1995 + n)
    day = np.round(128 - 0.3 * (year - 1995) + rng.normal(0, 4, n))
    day[rng.integers(20, 28)] += rng.integers(12, 17)
    return {"год": [str(v) for v in year], "цветение": [f"{v:.0f}" for v in day]}
