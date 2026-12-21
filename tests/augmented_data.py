"""Учебный набор BioStat «Новые сорта»: augmented RCBD — 4 стандарта в 5 блоках и 25 новых сортов по разу.

Отклик имитирован (seed 21): 60 + эффект сорта + блок + шум.
"""

import numpy as np


def augmented_columns() -> dict[str, list]:
    rng = np.random.default_rng(21)
    checks = {"St1": 0.0, "St2": 2.0, "St3": -2.5, "St4": 1.0}
    out: dict[str, list] = {"блок": [], "сорт": [], "урожай": []}
    number = 0
    for b in range(1, 6):
        effect = rng.normal(0, 3)
        entries = dict(checks)
        for _ in range(5):
            number += 1
            entries[f"N{number:02d}"] = float(rng.normal(0.5, 3.5))
        for name, gen in entries.items():
            out["блок"].append(f"B{b}")
            out["сорт"].append(name)
            out["урожай"].append(round(float(60 + gen + effect + rng.normal(0, 1.5)), 1))
    return out
