"""Сглаживание loess (Cleveland 1979) без квадратичного времени на больших выборках.

statsmodels подгоняет прямую в каждой точке по 2/3 всех данных: 20 000 точек — 20 с, в
браузере минута, а график остатков рисуется у каждой регрессии. На больших выборках прямые
подгоняются через шаг 1 % размаха x, между ними — интерполяция: так по умолчанию делает
lowess в R (delta = 0.01·diff(range(x))).
"""

from __future__ import annotations

import numpy as np

_DENSE = 2000  # точек больше — подгонка с шагом; меньше — в каждой точке, как раньше
_STEP = 0.01


def dense_step(x: np.ndarray) -> float:
    """Шаг по x между подгонками; 0 — подгонка в каждой точке."""
    return _STEP * float(np.ptp(x)) if x.size > _DENSE else 0.0


def smooth(x: np.ndarray, y: np.ndarray, frac: float, iterations: int) -> np.ndarray:
    """Пары (x, сглаженное y) по возрастанию x."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    order = np.argsort(x, kind="stable")
    return lowess(y[order], x[order], frac=frac, it=iterations, delta=dense_step(x), is_sorted=True)
