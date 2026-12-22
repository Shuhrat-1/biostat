"""Учебный набор BioStat «Остатки фунгицида»: 3 срока после обработки × 14 проб, мг/кг, предел 0.05.

Медианы модели 0.40, 0.15 и 0.05 мг/кг, разброс логарифма 0.8. Значения ниже предела записаны «<0.05».
"""

from __future__ import annotations

import numpy as np

TERMS = {"3 дня": 0.40, "7 дней": 0.15, "14 дней": 0.05}
LIMIT = 0.05


def residue_columns(seed: int = 5) -> dict[str, list]:
    rng = np.random.default_rng(seed)
    out: dict[str, list] = {"срок": [], "остаток": []}
    for name, median in TERMS.items():
        for v in np.exp(rng.normal(np.log(median), 0.8, 14)):
            out["срок"].append(name)
            out["остаток"].append(f"{v:.3f}" if round(v, 3) >= LIMIT else f"<{LIMIT}")
    return out
