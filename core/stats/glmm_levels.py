"""Алгебра случайных факторов GLMM: Z из индикаторов хранится номерами уровней, H = I + ΛZᵀWZΛ — блоками.

Внутри одного фактора уровни не пересекаются, поэтому блок самого крупного фактора диагонален и исключается
точно; остаётся плотная матрица размера остальных факторов. Фактор «наблюдение» с тысячей уровней рядом с
десятью фермами — система 10 × 10, а не 1010 × 1010.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg, sparse


class Levels:
    """Матрица Z: у строки ровно один уровень каждого фактора. codes — номера столбцов Z, строки × факторы."""

    def __init__(self, z: sparse.csr_matrix, groups: list[np.ndarray]) -> None:
        self.codes = np.column_stack([np.asarray(z[:, idx].argmax(axis=1)).ravel() + idx[0] for idx in groups])
        self.q = z.shape[1]
        if z.nnz != self.codes.size or not np.all(z.data == 1):
            raise TypeError("Z — индикаторы уровней: в строке по одной единице на фактор")
        big = int(np.argmax([idx.size for idx in groups]))
        self.big, self.rest = groups[big], np.concatenate([np.zeros(0, int)] + [g for i, g in enumerate(groups) if i != big])
        self.place = np.zeros(self.q, dtype=int)  # номер столбца внутри своего блока
        self.place[self.big], self.place[self.rest] = np.arange(self.big.size), np.arange(self.rest.size)
        self.is_big = np.arange(len(groups)) == big

    def times(self, u: np.ndarray) -> np.ndarray:
        """Z·u."""
        return u[self.codes].sum(axis=1)

    def transposed(self, v: np.ndarray) -> np.ndarray:
        """Zᵀ·v; v — столбец или матрица."""
        if v.ndim == 2:
            return np.column_stack([self.transposed(column) for column in v.T])
        return np.bincount(self.codes.ravel(), np.repeat(v, self.codes.shape[1]), self.q)


def _cholesky(schur: np.ndarray) -> tuple[np.ndarray, bool]:
    """Холецкий дополнения Шура. H ≥ I, поэтому и дополнение ≥ I: меньшие собственные числа — погрешность
    вычитания при огромных весах (поиск заглянул далеко за разумные θ), их поднимаем до 1."""
    try:
        return linalg.cho_factor(schur, check_finite=False)
    except np.linalg.LinAlgError:
        if not np.all(np.isfinite(schur)):
            raise
        values, vectors = np.linalg.eigh((schur + schur.T) / 2)
        return linalg.cho_factor((vectors * np.maximum(values, 1.0)) @ vectors.T, check_finite=False)


class Penalised:
    """H = I + ΛZᵀWZΛ, разложенная с исключением крупного фактора."""

    def __init__(self, z: Levels, lam: np.ndarray, w: np.ndarray) -> None:
        self.z = z
        big, rest = z.place[z.codes[:, z.is_big][:, 0]], z.place[z.codes[:, ~z.is_big]]
        large, small, r = lam[z.big], lam[z.rest], z.rest.size
        self.diagonal = 1 + large ** 2 * np.bincount(big, w, z.big.size)
        self.logdet = float(np.log(self.diagonal).sum())
        self.across = np.zeros((z.big.size, r))  # D⁻¹·(блок крупный × остальные)
        if not r:
            return
        inner = np.eye(r)
        for a in rest.T:
            self.across += np.bincount(big * r + a, w, z.big.size * r).reshape(-1, r)
            for b in rest.T:
                inner += np.outer(small, small) * np.bincount(a * r + b, w, r * r).reshape(r, r)
        block = self.across * np.outer(large, small)
        self.across = block / self.diagonal[:, None]
        self._chol = _cholesky(inner - block.T @ self.across)
        self.logdet += float(2 * np.log(np.diag(self._chol[0])).sum())

    def solve(self, right: np.ndarray) -> np.ndarray:
        """H⁻¹·right."""
        z, out = self.z, np.zeros(right.shape)
        scaled = (right[z.big].T / self.diagonal).T
        if z.rest.size:
            out[z.rest] = linalg.cho_solve(self._chol, right[z.rest] - self.across.T @ right[z.big], check_finite=False)
            scaled = scaled - self.across @ out[z.rest]
        out[z.big] = scaled
        return out

    def inverse_diagonal(self) -> np.ndarray:
        """Диагональ H⁻¹."""
        z, out = self.z, np.zeros(self.z.q)
        out[z.big] = 1 / self.diagonal
        if z.rest.size:
            inner = linalg.cho_solve(self._chol, np.eye(z.rest.size), check_finite=False)
            out[z.rest] = np.diag(inner)
            out[z.big] += np.einsum("ij,ij->i", self.across @ inner, self.across)
        return out

    def row_products(self, lam: np.ndarray) -> np.ndarray:
        """(ZΛH⁻¹) на своих уровнях строки: строки × факторы. Остальные элементы для градиента не нужны."""
        z, codes = self.z, self.z.codes
        big = z.place[codes[:, z.is_big][:, 0]]
        out = np.zeros(codes.shape)
        out[:, z.is_big] = (lam[codes[:, z.is_big][:, 0]] / self.diagonal[big])[:, None]
        if not z.rest.size:
            return out
        inner = linalg.cho_solve(self._chol, np.eye(z.rest.size), check_finite=False)
        slanted = self.across @ inner  # −(H⁻¹: крупный × остальные)
        rest = z.place[codes[:, ~z.is_big]]
        own, others = lam[codes[:, z.is_big]], lam[codes[:, ~z.is_big]]
        cross = slanted[big[:, None], rest]
        both = inner[rest[:, :, None], rest[:, None, :]]
        around = np.einsum("ij,ij->i", slanted, self.across)[big]
        out[:, z.is_big] += own * around[:, None] - (others * cross).sum(axis=1, keepdims=True)
        out[:, ~z.is_big] = np.einsum("ij,ijk->ik", others, both) - own * cross
        return out
