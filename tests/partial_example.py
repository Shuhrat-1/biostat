"""Учебный набор BioStat «Черви и урожай»: 36 полей, дождевые черви, органика в почве, урожай.

Имитация: и червей, и урожая больше там, где больше органики; напрямую они не связаны.
"""

from __future__ import annotations

import numpy as np


def worm_columns(seed: int = 36, n: int = 36) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    organic = np.round(rng.uniform(1.5, 5.5, n), 1)
    worms = np.maximum(0, np.round(110 + 35 * (organic - 3.5) + rng.normal(0, 30, n)))
    crop = 4.6 + 0.75 * (organic - 3.5) + rng.normal(0, 0.65, n)
    return {"черви": [f"{v:.0f}" for v in worms], "урожай": [f"{v:.2f}" for v in crop], "органика": [f"{v:.1f}" for v in organic]}
