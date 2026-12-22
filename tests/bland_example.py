"""Учебный набор BioStat «Влажность зерна»: 40 проб, полевой прибор и сушка в лаборатории, %.

Имитация: прибор завышает на 0.6 и ошибается сильнее (SD 0.6), чем лаборатория (0.2).
"""

from __future__ import annotations

import numpy as np


def moisture_columns(seed: int = 12) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    true = rng.uniform(11, 26, 40)
    lab = true + rng.normal(0, 0.2, 40)
    device = true + 0.6 + rng.normal(0, 0.6, 40)
    return {"прибор": [f"{v:.1f}" for v in device], "лаборатория": [f"{v:.1f}" for v in lab]}
