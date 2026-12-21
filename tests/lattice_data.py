"""Учебный набор BioStat «Решётка»: тройная решётка 4 × 4 (16 сортов, блоки по 4, 3 повторности).

Повторность 1 — строки квадрата 4 × 4, 2 — столбцы, 3 — классы латинского квадрата
(i + j) mod 4: каждый блок третьей повторности встречает каждый блок первых двух по разу.
Метки блоков уникальны (R1B1 …): так карта видит раскладку и без колонки повторностей.
Отклик имитирован (seed 7): 50 + эффект сорта + повторность + неполный блок + шум.
"""

import numpy as np


def lattice_columns() -> dict[str, list]:
    rng = np.random.default_rng(7)
    gen = rng.normal(0, 3, 16)
    out: dict[str, list] = {"повторность": [], "блок": [], "сорт": [], "урожай": []}
    groupings = [lambda i, j: i, lambda i, j: j, lambda i, j: (i + j) % 4]
    for r, key in enumerate(groupings, start=1):
        rep_eff = rng.normal(0, 1)
        block_eff = rng.normal(0, 2.5, 4)
        for b in range(4):
            for i in range(4):
                for j in range(4):
                    if key(i, j) != b:
                        continue
                    g = 4 * i + j
                    y = 50 + gen[g] + rep_eff + block_eff[b] + rng.normal(0, 1.2)
                    out["повторность"].append(f"R{r}")
                    out["блок"].append(f"R{r}B{b + 1}")
                    out["сорт"].append(f"S{g + 1:02d}")
                    out["урожай"].append(round(float(y), 2))
    return out
