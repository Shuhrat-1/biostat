"""numpy.linalg в Pyodide теряет LinAlgError: ядро на сайте должно вести себя как на компьютере."""

import random
import sys
from functools import wraps

import numpy as np
import pytest

from core import browser_linalg
from core.runner import run_method
from core.validation.parser import parse_file

INNER = getattr(np.linalg, "_linalg", None) or np.linalg.linalg
SINGULAR, INDEFINITE = np.array([[1.0, 2], [2, 4]]), np.array([[1.0, 2], [2, 1]])
SHAPES = {"cholesky": lambda a: np.shape(a), "inv": lambda a: np.shape(a), "solve": lambda a, b: np.shape(b),
          "svd": lambda a, *_: np.shape(a)[:1]}


@pytest.fixture
def browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """Как в WebAssembly: вместо исключения — NaN (снято с Pyodide 0.26.4 на сайте 25.12.2026)."""
    def silent(fn, shape):
        @wraps(fn)
        def quiet(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except np.linalg.LinAlgError:
                return np.full(shape(*args), np.nan)
        return quiet

    for name, shape in SHAPES.items():
        fn = silent(getattr(np.linalg, name), shape)
        monkeypatch.setattr(np.linalg, name, fn)
        monkeypatch.setattr(INNER, name, fn)


FAILURES = {"cholesky": lambda: np.linalg.cholesky(INDEFINITE), "inv": lambda: np.linalg.inv(SINGULAR),
            "inv, стопка": lambda: np.linalg.inv(np.stack([np.eye(2), SINGULAR])),
            "solve": lambda: np.linalg.solve(SINGULAR, np.ones(2)), "solve, матрица": lambda: np.linalg.solve(SINGULAR, np.eye(2)),
            "svd": lambda: np.linalg.svd(np.full((2, 2), np.nan), compute_uv=False)}


@pytest.mark.parametrize("name", FAILURES)
def test_repair_raises_where_the_browser_is_silent(browser: None, name: str) -> None:
    assert np.isnan(FAILURES[name]()).any()
    browser_linalg.repair()
    with pytest.raises(np.linalg.LinAlgError):
        FAILURES[name]()


def test_repair_leaves_answers_and_missing_inputs_alone(browser: None) -> None:
    """NaN на входе inv и solve на компьютере не ошибка — и в браузере не должен ею стать."""
    browser_linalg.repair()
    assert np.allclose(np.linalg.inv(2 * np.eye(2)), np.eye(2) / 2)
    assert np.allclose(np.linalg.pinv(SINGULAR) @ SINGULAR @ np.linalg.pinv(SINGULAR), np.linalg.pinv(SINGULAR))
    assert np.isnan(np.linalg.inv(np.full((2, 2), np.nan))).all() and np.isnan(np.linalg.solve(np.eye(2), [np.nan, np.nan])).all()
    assert np.linalg.inv(np.zeros((0, 0))).shape == (0, 0)


def test_only_the_browser_is_repaired(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(browser_linalg, "repair", lambda: calls.append(1))
    browser_linalg.repair_in_browser()
    monkeypatch.setattr(sys, "platform", "emscripten")
    browser_linalg.repair_in_browser()
    assert calls == [1]


def _sorts_with_a_lost_dose() -> object:
    """Сорт × доза в 4 блоках, у «Нивы» нет дозы 60: компонента «блок.сорт» отрицательна, шаг REML выходит за границу."""
    rng, rows = random.Random(7), ["блок;сорт;доза;y"]
    for b in range(4):
        for i, sort in enumerate(("Заря", "Нива", "Рассвет")):
            rows += [f"Б{b};{sort};{dose};{3.5 + 0.4 * i + 0.015 * dose + 0.25 * b + rng.gauss(0, 0.25):.2f}"
                     for dose in (0, 60, 120) if (sort, dose) != ("Нива", 60)]
    return parse_file("\n".join(rows).encode())


def _mixed(table: object) -> dict:
    columns = {"value": "y", "factor_a": "сорт", "stratum_1": "блок", "stratum_2": "сорт"}
    return run_method(table, "mixed_model", columns, {}, module="core.stats.mixed", kind="structured").to_dict()


def test_reml_past_the_boundary_gives_the_same_numbers_in_the_browser(browser: None) -> None:
    """25.12.2026 на сайте здесь было «Расчёт не удался (ValueError)»; pytest и R ошибки не видели."""
    table = _sorts_with_a_lost_dose()
    assert _mixed(table)["warnings"][0]["code"] != "negative_variance_component"
    browser_linalg.repair()
    fixed = _mixed(table)
    assert [w["code"] for w in fixed["warnings"]] == ["negative_variance_component"]
    assert fixed["statistics"]["sigma2_блок.сорт"] < 0 and len(fixed["parameters"]["comparisons"]) == 3
