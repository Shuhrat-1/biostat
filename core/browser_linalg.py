"""numpy.linalg в браузере: вернуть ошибки, которые теряет WebAssembly.

О вырожденной или не положительно определённой матрице numpy узнаёт по флагам процессора, а у WebAssembly их нет.
Поэтому в Pyodide ``cholesky``, ``inv``, ``solve`` и ``svd`` вместо LinAlgError молча отдают матрицу из NaN, и все
``except LinAlgError`` — в ядре и в statsmodels — не срабатывают: 25.12.2026 на сайте так падал REML, шаг которого
вышел за границу положительной определённости. На компьютере (pytest, R-сверка) этого не видно. Функции
``scipy.linalg`` проверяют код возврата LAPACK сами, их чинить не нужно.
"""

from __future__ import annotations

import sys
from functools import wraps
from typing import Any, Callable

import numpy as np
from numpy.linalg import LinAlgError


def _finite(*arrays: Any) -> bool:
    return all(np.isfinite(a).all() for a in arrays)


def _lost(out: np.ndarray, axes: int) -> bool:
    """Хотя бы одна матрица (вектор) стопки целиком из NaN — так LAPACK-обёртка numpy отмечает сбой."""
    return out.size > 0 and bool(np.isnan(out).all(axis=tuple(range(-axes, 0))).any())


def _cholesky(out: np.ndarray, a: Any) -> str | None:
    return "Matrix is not positive definite" if _lost(out, 2) else None


def _inv(out: np.ndarray, a: Any) -> str | None:
    return "Singular matrix" if _lost(out, 2) and _finite(a) else None


def _solve(out: np.ndarray, a: Any, b: Any) -> str | None:
    return "Singular matrix" if _lost(out, min(out.ndim, 2)) and _finite(a, b) else None


def _svd(out: Any, a: Any, *_: Any) -> str | None:
    return "SVD did not converge" if _lost(out[1] if isinstance(out, tuple) else out, 1) else None


CHECKS: dict[str, Callable[..., str | None]] = {"cholesky": _cholesky, "inv": _inv, "solve": _solve, "svd": _svd}


def strict(fn: Callable, check: Callable[..., str | None]) -> Callable:
    """Та же функция, но сбой, отмеченный NaN, снова поднимает LinAlgError."""
    @wraps(fn)
    def checked(*args: Any, **kwargs: Any) -> Any:
        out = fn(*args, **kwargs)
        if (message := check(out, *args)) is not None:
            raise LinAlgError(message)
        return out

    return checked


def repair() -> None:
    """Заменить функции в numpy.linalg и в его внутреннем модуле: оттуда svd берёт pinv."""
    inner = getattr(np.linalg, "_linalg", None) or np.linalg.linalg  # имя в NumPy 2 и 1
    for name, check in CHECKS.items():
        fixed = strict(getattr(np.linalg, name), check)
        setattr(np.linalg, name, fixed)
        setattr(inner, name, fixed)


def repair_in_browser() -> None:
    """Вызов из ``core/__init__``: до scipy и statsmodels, только в Pyodide."""
    if sys.platform == "emscripten":
        repair()
