"""Учебный набор BioStat «Поражение листьев»: 60 листьев, два эксперта, четыре категории.

Имитация: у листа есть истинная степень поражения; эксперт видит её с ошибкой, второй ставит оценку чуть выше.
"""

from __future__ import annotations

import numpy as np

LEVELS = ("нет", "слабое", "среднее", "сильное")
SHARES = (0.30, 0.30, 0.25, 0.15)


def rater_columns(seed: int = 12) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    true = rng.choice(4, 60, p=SHARES)

    def seen(shift: float) -> list[str]:
        return [LEVELS[int(np.clip(round(v), 0, 3))] for v in true + shift + rng.normal(0, 0.45, 60)]

    return {"эксперт А": seen(0.0), "эксперт Б": seen(0.25)}
