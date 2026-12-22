"""Учебный набор BioStat «Купил бы»: 24 дегустатора пробуют три сорта яблок и отвечают «да» или «нет».

Имитация: одни дегустаторы говорят «да» чаще других, поэтому ответы одного человека похожи.
"""

from __future__ import annotations

import numpy as np

VARIETIES = ("Гала", "Голден", "Фуджи")


def tasting_answers(seed: int = 22) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    person = rng.normal(0, 1.6, 24)[:, None]
    yes = person + np.array([-1.2, -0.2, 0.9]) + rng.logistic(0, 0.6, (24, 3)) > 0
    rows = [(f"д{i + 1}", v, "да" if yes[i, j] else "нет") for i in range(24) for j, v in enumerate(VARIETIES)]
    return dict(zip(("дегустатор", "сорт", "купил бы"), map(list, zip(*rows))))
