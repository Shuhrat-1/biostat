"""Единицы и начало отсчёта ковариаты не меняют модель: log L, P и дисперсии те же.

До 22.12.2026 с ковариатой «год» порядковая модель отвечала «параметры не оцениваются», смешанная —
«REML не сошёлся» или (при большем сдвиге) молча давала другие дисперсии; бета-регрессия с
ковариатой порядка 1e-6 останавливалась не в максимуме.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from core.report.schema import StatResult
from core.stats.beta_regression import beta_regression
from core.stats.categorical import ordinal_regression
from core.stats.glmm import glmm_analysis
from core.stats.mixed import mixed_model

_RNG = np.random.default_rng(5)
_X = _RNG.uniform(0, 1, 80)
_G = np.resize(list("ab"), 80).tolist()
_S = np.repeat([f"s{i}" for i in range(16)], 5).tolist()
_ETA = -0.3 + 1.2 * _X + 0.5 * (np.array(_G) == "b")
_P = 1 / (1 + np.exp(-_ETA))
_COUNTS = _RNG.binomial(20, _P).astype(float).tolist()
_SHARES = np.clip(_RNG.beta(8 * _P, 8 - 8 * _P), 0.01, 0.99).tolist()
_SCORES = np.array(["l", "m", "h"])[np.digitize(_ETA + _RNG.logistic(size=80), [-0.2, 1])].tolist()
_Y = (_ETA + _RNG.normal(size=80) + np.repeat(_RNG.normal(size=16), 5)).tolist()

_MODELS: dict[str, Callable[[list[float]], StatResult]] = {
    "beta": lambda x: beta_regression(_SHARES, factor_a=_G, covariate=x),
    "logit": lambda x: ordinal_regression(_SCORES, factor_a=_G, covariate=x, levels="l, m, h"),
    "probit": lambda x: ordinal_regression(_SCORES, factor_a=_G, covariate=x, levels="l, m, h", link="probit"),
    "glmm": lambda x: glmm_analysis(_COUNTS, _S, factor_a=_G, covariate=x, n_trials=20),
    "mixed": lambda x: mixed_model(_Y, _G, _S, covariate=x),
}


@pytest.mark.parametrize("name", list(_MODELS))
def test_units_and_origin_of_the_covariate_do_not_matter(name: str) -> None:
    """Сдвиг на 2000, миллионы и миллионные доли; взаимодействие с фактором включено."""
    fit = _MODELS[name]
    base = fit(_X.tolist())
    assert base.statistics
    for scale, shift in ((1.0, 2000.0), (1e6, 0.0), (1e-6, 0.0), (1e3, 1e6)):
        res = fit((_X * scale + shift).tolist())
        assert res.statistics == pytest.approx(base.statistics, rel=1e-4, abs=1e-6), (scale, shift)
        assert {w.code for w in res.warnings} == {w.code for w in base.warnings}


def test_thresholds_follow_the_origin_of_the_covariate() -> None:
    """Пороги порядковой модели при x + 2000 сдвигаются на 2000·β, а их SE — дельта-методом."""
    slope = [ordinal_regression(_SCORES, covariate=(_X + s).tolist(), levels="l, m, h") for s in (0, 2000)]
    b = slope[0].parameters["coefficients"][0]
    first, moved = ([t["estimate"] for t in r.parameters["thresholds"]] for r in slope)
    assert np.subtract(moved, first) == pytest.approx([2000 * b["estimate"]] * 2, rel=1e-5)
    assert slope[1].parameters["thresholds"][0]["se"] == pytest.approx(2000 * b["se"], rel=2e-3)
