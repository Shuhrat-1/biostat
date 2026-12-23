"""Точный градиент −2ℓ модели GLMM (Лаплас и адаптивная квадратура) по (θ, β).

Производные разностями требовали новой моды на каждый параметр, а гессиан — на каждую пару: 24 варианта
считались четверть минуты, в браузере минуту. Точный градиент стоит примерно одного вычисления −2ℓ.

−2ℓ = −2Σ log f(y | η) + ‖u‖² + log det H, H = I + AᵀWA, A = ZΛ, η = Xβ + Au + смещение, u — условная мода:

- в моде производная первых двух слагаемых по u равна нулю, остаётся явная часть;
- log det H зависит от η через W и от θ явно; du/d(θ, β) берётся из условия моды Aᵀs(η) − u = 0 одним
  решением системы с наблюдаемой информацией J = I + AᵀDA, D = −ds/dη (сопряжённый метод);
- в квадратуре узлы едут вместе с модой и масштабом 1/√H_jj: те же два пути с весами по группам.

Проверка — разности самой −2ℓ (tests/test_glmm.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from core.stats.glmm_levels import Penalised
from core.stats.glmm_links import derivatives


def gradient(d: Any, fit: dict, nodes: dict | None = None) -> np.ndarray:
    """d(−2ℓ)/d(θ, β). fit — мода (u, w, lam, lu); nodes — вклады узлов квадратуры или None (Лаплас)."""
    z, lam, u, codes = d.levels, fit["lam"], fit["u"], d.levels.codes
    score, _, observed, dw = derivatives(d.link, d.y, d.m, fit["eta"])
    spread = fit["lu"].row_products(lam)  # A·H⁻¹ на уровнях строки
    pull = np.zeros(u.size) if nodes is None else nodes["mode"]  # d(Σ log ∫)/du: в моде Лапласа ноль
    if nodes is not None:
        spread = spread * nodes["scale"][codes]
    c = (lam[codes] * spread).sum(axis=1) * dw  # d log det H/dη через W
    info = fit["lu"] if d.link in ("logit", "log") else Penalised(z, lam, observed)
    back = info.solve(lam * z.transposed(c) - 2 * pull)
    along = c - observed * z.times(lam * back)
    own, moved = u[codes], z.transposed(score)
    direct = score @ own if nodes is None else np.array([nodes["theta"]])
    by_theta = -2 * direct + along @ own + 2 * fit["w"] @ spread + [back[idx] @ moved[idx] for idx in d.groups]
    return np.r_[by_theta, d.x.T @ (along - 2 * (score if nodes is None else nodes["score"]))]
