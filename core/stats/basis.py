"""Ортонормированный базис плана (QR-репараметризация) для итеративных подгонок.

BFGS, численные производные и обращение XᵀV⁻¹X зависят от единиц и начала отсчёта ковариаты: с
колонкой «год» (2015–2024) или концентрацией в моль/л подгонка останавливалась не в максимуме.
Модель подгоняется на z = Q√n, оценки возвращаются в исходные единицы: β = Tγ, Cov β = T·Cov γ·Tᵀ.
"""

from __future__ import annotations

from math import comb

import numpy as np


def orthonormal(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """z и T: x·β = z·γ, β = T·γ. План полного ранга; у столбца единиц z = 1 (T верхнетреугольная)."""
    q, r = np.linalg.qr(x)
    root = np.sqrt(len(x)) * np.where(np.diag(r) < 0, -1.0, 1.0)
    return q * root, np.linalg.inv(r / root[:, None])


def _norms(design: np.ndarray) -> np.ndarray:
    """Длины столбцов; у нулевого — 1. Сначала делится на максимум: квадраты чисел 1e-200 обращаются в ноль."""
    top = np.abs(design).max(axis=0, initial=0.0)
    top = np.where(top > 0, top, 1.0)
    return top * np.maximum(np.linalg.norm(design / top, axis=0), 1.0)


def least_squares(design: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int]:
    """β̂ и ранг при столбцах единичной длины.

    Порог ранга у lstsq общий для всех столбцов: рядом с [1] ковариата в КОЕ/мл (1e9) или в молях
    (1e-9) отбрасывала другие столбцы или сама считалась нулевой.
    """
    size = _norms(design)
    beta, _, rank, _ = np.linalg.lstsq(design / size, y, rcond=None)
    return beta / size, int(rank)


def matrix_rank(design: np.ndarray) -> int:
    """Ранг плана при столбцах единичной длины."""
    return int(np.linalg.matrix_rank(design / _norms(design)))


def gram_inverse(design: np.ndarray) -> np.ndarray:
    """(XᵀX)⁻ через псевдообратную к плану со столбцами единичной длины (без возведения cond в квадрат)."""
    size = _norms(design)
    back = np.linalg.pinv(design / size, rcond=np.finfo(float).eps * max(design.shape)) / size[:, None]
    return back @ back.T


def raw_powers(degree: int, centre: float, scale: float) -> np.ndarray:
    """B: коэффициенты при ((x − centre)/scale)^k → коэффициенты при x^j (бином Ньютона)."""
    return np.array([[comb(k, j) * (-centre) ** (k - j) / scale ** k if k >= j else 0.0
                      for k in range(degree + 1)] for j in range(degree + 1)])
