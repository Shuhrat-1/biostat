"""Учебный набор BioStat «Жуки в чашках»: 3 обработки × 7 чашек × 8 жуков, срок гибели в днях.

Осмотр раз в день, конец опыта — 14-й день (живые цензурированы). Риск зависит от обработки,
массы жука и чашки (общий для чашки случайный вклад), поэтому жуки одной чашки похожи.
"""

from __future__ import annotations

import numpy as np

TREATMENTS = {"контроль": 0.0, "препарат А": 0.7, "препарат Б": 1.5}
LAST_DAY = 14


def beetle_columns(seed: int = 10) -> dict[str, list]:
    rng = np.random.default_rng(seed)
    out: dict[str, list] = {"чашка": [], "обработка": [], "масса": [], "дни": [], "погиб": []}
    for i, (name, effect) in enumerate(TREATMENTS.items()):
        for dish in range(7):
            shared = rng.normal(0, 0.7)
            for mass in rng.normal(24, 3, 8).round(1):
                day = int(np.ceil(rng.exponential(18 * np.exp(-(effect + shared - 0.09 * (mass - 24))))))
                row = (f"Ч{i * 7 + dish + 1:02d}", name, float(mass), min(day, LAST_DAY), int(day <= LAST_DAY))
                for key, v in zip(out, row):
                    out[key].append(v)
    return out
