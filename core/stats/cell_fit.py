"""Средние ячеек A × B, их ковариации и df контрастов: общая основа простых и главных эффектов.

Ошибка зависит от раскладки (карта: B1, B2):
- нет блоков — MS внутри ячеек;
- в каждом блоке каждое сочетание ровно раз — остаток аддитивной модели «блок + ячейка» (RCBD);
- иначе, а также при крупных делянках — REML: блок случаен, крупная делянка («блок.делянка») случайна,
  при нескольких строках сочетания в блоке случайна и ячейка блока, чтобы строки одной делянки не считались
  повторностями; df — Кенварда–Роджера (Welham, гл. 16).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from core.stats.basis import orthonormal
from core.stats.cld import compact_letters
from core.stats.qrange import q_criticals, range_sf
from core.stats.reml import contrast_dfs, kenward_roger_df, reml_fit


@dataclass
class CellFit:
    """Средние ячеек (в порядке таблицы ячеек), их ковариации и df: строк-контрастов и гипотез L·μ = 0."""

    means: np.ndarray
    cov: np.ndarray
    row_dfs: Callable[[np.ndarray], np.ndarray]
    test_df: Callable[[np.ndarray], float]
    ms: float | None = None  # средний квадрат ошибки; у REML единой ошибки нет
    df: float | None = None

    def se(self, rows: np.ndarray) -> np.ndarray:
        return np.sqrt(np.einsum("ij,jk,ik->i", rows, self.cov, rows))

    def test(self, rows: np.ndarray) -> dict:
        """F = W/q гипотезы rows·μ = 0; строки линейно независимы."""
        b, q = rows @ self.means, len(rows)
        f = float(b @ np.linalg.solve(rows @ self.cov @ rows.T, b)) / q
        ddf = self.test_df(rows)
        return {"df": q, "F": f, "ddf": ddf, "p": float(stats.f.sf(f, q, ddf))}


def fixed_fit(cells: pd.DataFrame, ms: float, df: float) -> CellFit:
    """Одна ошибка на все ячейки: Var(ȳ) = MS/n."""
    return CellFit(cells["mean"].to_numpy(float), np.diag(ms / cells["n"].to_numpy(float)),
                   lambda rows: np.full(len(rows), float(df)), lambda rows: float(df), ms, df)


def block_error(frame: pd.DataFrame) -> tuple[float, int]:
    """MS и df остатка «блок + ячейка», когда каждое сочетание стоит в каждом блоке ровно раз."""
    y = frame["y"]
    cell, block = (y.groupby([frame[k] for k in keys]).transform("mean") for keys in (["a", "b"], ["block"]))
    rest = y - cell - block + y.mean()
    n_blocks = frame["block"].nunique()
    df = (n_blocks - 1) * (len(frame) // n_blocks - 1)
    return float((rest ** 2).sum()) / df if df else 0.0, df


def random_keys(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Случайные члены REML: блок, крупная делянка в нём и — при повторных строках — ячейка."""
    outer = [k for k in ("block", "whole") if k in frame]
    out = {".".join(outer[:i + 1]): outer[:i + 1] for i in range(len(outer))}
    if frame.groupby([*outer, "a", "b"]).size().max() > 1:
        out["cell"] = [*outer, "a", "b"]
    return out


def reml_cells(frame: pd.DataFrame, cells: pd.DataFrame) -> tuple[CellFit | None, dict[str, float]]:
    """Средние ячеек по REML и компоненты дисперсии; None — итерации не сошлись."""
    at = {(a, b): i for i, (a, b) in enumerate(zip(cells["a"], cells["b"]))}
    x = np.eye(len(at))[[at[key] for key in zip(frame["a"], frame["b"])]]
    keys = random_keys(frame)
    zs = [np.eye(ids.max() + 1)[ids] for ids in (frame.groupby(k, sort=False).ngroup().to_numpy() for k in keys.values())]
    q, back = orthonormal(x)
    fit = reml_fit(frame["y"].to_numpy(float), q, zs)
    if not fit["converged"]:
        return None, {}
    components = dict(zip([*keys, "residual"], map(float, fit["theta"])))
    return CellFit(back @ fit["beta"], back @ fit["phi"] @ back.T, lambda rows: contrast_dfs(fit, rows @ back),
                   lambda rows: kenward_roger_df(fit, (rows @ back).T)), components


# --- Сравнения средних ---------------------------------------------------------------------------


def successive(rows: np.ndarray) -> np.ndarray:
    """k − 1 независимых разностей соседних строк: «все средние равны»."""
    return rows[1:] - rows[:-1]


def tukey_family(fit: CellFit, rows: np.ndarray, names: list[str], alpha: float) -> tuple[list[dict], dict | None]:
    """Все пары средних rows·μ: Тьюки–Крамер на своих SED и df пары; буквы."""
    pairs, means = list(combinations(range(len(rows)), 2)), rows @ fit.means
    delta = np.array([rows[j] - rows[i] for i, j in pairs])  # group2 − group1
    diff, sed, dfs = delta @ fit.means, fit.se(delta), fit.row_dfs(delta)
    p = range_sf(np.abs(diff) / sed * np.sqrt(2), len(rows), dfs)
    half = q_criticals(alpha, len(rows), dfs) / np.sqrt(2) * sed
    out = [{"group1": names[i], "group2": names[j], "mean_diff": float(diff[k]), "sed": float(sed[k]), "df": float(dfs[k]),
            "p_adj": float(p[k]), "ci_lower": float(diff[k] - half[k]), "ci_upper": float(diff[k] + half[k]),
            "reject": bool(p[k] < alpha)} for k, (i, j) in enumerate(pairs)]
    return out, compact_letters(names, list(means), out)
