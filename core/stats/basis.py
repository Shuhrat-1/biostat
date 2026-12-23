"""Ортонормированный базис плана (QR-репараметризация) для итеративных подгонок.

BFGS, численные производные и обращение XᵀV⁻¹X зависят от единиц и начала отсчёта ковариаты: с
колонкой «год» (2015–2024) или концентрацией в моль/л подгонка останавливалась не в максимуме.
Модель подгоняется на z = Q√n, оценки возвращаются в исходные единицы: β = Tγ, Cov β = T·Cov γ·Tᵀ.
"""

from __future__ import annotations

import numpy as np


def orthonormal(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """z и T: x·β = z·γ, β = T·γ. План полного ранга; у столбца единиц z = 1 (T верхнетреугольная)."""
    q, r = np.linalg.qr(x)
    root = np.sqrt(len(x)) * np.where(np.diag(r) < 0, -1.0, 1.0)
    return q * root, np.linalg.inv(r / root[:, None])
