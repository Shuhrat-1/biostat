"""Учебный набор BioStat «Твёрдость плодов»: 20 яблок, три прибора, кг/см².

Имитация: случайная ошибка у приборов одна (0.35), но третий завышает на 0.7 — его надо калибровать.
"""

from __future__ import annotations

import numpy as np

SHIFTS = (0.0, 0.1, 0.7)


def firmness_columns(seed: int = 5) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    y = rng.normal(7, 0.9, (20, 1)) + np.array(SHIFTS) + rng.normal(0, 0.35, (20, 3))
    return {f"прибор {j + 1}": [f"{v:.1f}" for v in y[:, j]] for j in range(3)}
