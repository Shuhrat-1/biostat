"""Урожай кукурузы (milho, 33 года): BioStat против R — регрессия, частный F, step().

Эталон — вывод R владельца (lm, anova(m1, m2), step) на том же файле. Путь — шаблоны
моста (bridge.ts), как в браузере: файл → тип колонок → роли → метод.
Первая колонка без имени — годы; R читает её как имена строк, BioStat — как col1.
"""

from __future__ import annotations

import builtins
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bench_methods  # noqa: E402

from core.validation import recognizers  # noqa: E402, F401
from core.validation.parser import parse_file  # noqa: E402
from core.validation.recognize import recognize  # noqa: E402

DATA = (ROOT / "tests" / "data" / "milho.tsv").read_bytes()
XS = ",".join(f"x{i}" for i in range(1, 10))
N_LN_N = 33 * math.log(33)  # AIC по книге − AIC в R


def _load(types: dict[str, str] | None = None):
    builtins.__biostat_table = parse_file(DATA, type_overrides=types)
    builtins.__biostat_last = None
    return builtins.__biostat_table


def _run(method: str, kwargs: dict, types: dict[str, str] | None = None) -> dict:
    _load(types)
    bench_methods.exec_method(method, {"y": "y"}, kwargs)
    return builtins.__biostat_last.to_dict()


def _row(rows: list[dict], key: str, value: str) -> dict:
    return next(r for r in rows if r[key] == value)


def test_full_model_matches_lm() -> None:
    """summary(lm(y ~ ., milho)): R² 0.7476, adj 0.6488, F 7.569 на (9, 23), P 4.349e-05."""
    r = _run("multiple_regression", {"variables": XS})
    st, anova = r["statistics"], r["parameters"]["anova_table"][0]
    assert st["r_squared"] == pytest.approx(0.7476, abs=5e-5)
    assert st["adj_r_squared"] == pytest.approx(0.6488, abs=5e-5)
    assert (anova["df"], anova["F"], anova["p"]) == (9, pytest.approx(7.569, abs=5e-4),
                                                     pytest.approx(4.349e-05, rel=1e-3))
    x1 = _row(r["parameters"]["parameter_tests"], "term", "x1")
    assert (x1["estimate"], x1["se"], x1["t"]) == (pytest.approx(0.87691, abs=5e-6),
                                                   pytest.approx(0.18746, abs=5e-6),
                                                   pytest.approx(4.678, abs=5e-4))


@pytest.mark.parametrize("sub, f, p, rss_small", [
    ("x2,x3,x4,x5,x6,x7,x8,x9", 21.883, 0.0001039, 2741.2),   # e) anova(milho.lm2, milho.lm)
    ("x1,x2,x3,x4,x5", 2.37, 0.08231, 1983.7),                # g) без x6…x9
    ("x1,x2,x6,x9", 0.4909, 0.7796, 1554.6),                  # итог step() против полной
])
def test_submodel_partial_f_matches_anova(sub: str, f: float, p: float, rss_small: float) -> None:
    small, full = _run("multiple_regression", {"variables": XS, "submodel": sub})[
        "parameters"]["submodel_test"]
    assert small["rss"] == pytest.approx(rss_small, abs=0.05)
    assert full["rss"] == pytest.approx(1404.7, abs=0.05) and full["df_resid"] == 23
    assert full["F"] == pytest.approx(f, abs=5e-4 if f < 10 else 5e-3)
    assert full["p"] == pytest.approx(p, rel=2e-3)


def test_submodel_must_be_a_proper_part_of_the_model() -> None:
    with pytest.raises(ValueError, match="Подмодель"):
        _run("multiple_regression", {"variables": "x1,x2", "submodel": "x1,x3"})


def test_step_aic_path_matches_r() -> None:
    """step(milho.lm): −x7, −x8, −x4, −x3, −x5; AIC 141.79 … 137.13 (у R без N ln N)."""
    r = _run("stepwise_selection", {"variables": XS, "strategy": "backward_stepwise",
                                     "criterion": "AIC"})
    steps = r["parameters"]["steps"]
    assert [s["variable"] for s in steps] == ["x7", "x8", "x4", "x3", "x5"]
    aic_r = [s["aic"] - N_LN_N for s in steps]  # R печатает 2 знака: 141.79 (в шапке шага — 141.8)
    assert aic_r == pytest.approx([141.79, 140.03, 138.97, 138.02, 137.13], abs=0.01)
    assert r["parameters"]["selected"] == ["x1", "x2", "x6", "x9"]
    note = next(w for w in r["warnings"] if w["code"] == "aic_scale")
    assert note["params"]["shift"] == pytest.approx(N_LN_N, abs=0.01)


def test_year_column_left_numeric_names_the_dependent_pair() -> None:
    """«Переменные — все» с годами как числовой колонкой: col1 = 1929 + x1."""
    r = _run("multiple_regression", {"variables": ""})
    warn = next(w for w in r["warnings"] if w["code"] == "perfect_collinearity")
    assert warn["params"]["groups"] == "col1, x1"
    assert _run("multiple_regression", {"variables": ""}, {"col1": "id"})["statistics"][
        "r_squared"] == pytest.approx(0.7476, abs=5e-5)


@pytest.mark.parametrize("types, n", [(None, 11), ({"col1": "id"}, 10)])
def test_map_counts_the_trend_x1(types: dict | None, n: int) -> None:
    """x1 = 1…33 — тренд по годам, а не номер строки: карта считает его переменной."""
    fired = {f["id"]: f for f in recognize(_load(types), {"y": "y"})["fired"]}
    assert fired["A1.1"]["message"]["params"]["n"] == n
    assert fired["A1.5"]["message"]["params"]["k"] == n - 1
    assert "A1.6" not in fired
    json.dumps(fired)
