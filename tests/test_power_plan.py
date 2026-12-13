"""Повторность без пилотных данных: Welham Example 10.1, Table 10.3; способы задать вариацию."""
from __future__ import annotations

import pytest

from core.stats.power import replication_table
from core.stats.power_plan import background_s2, replication_plan


def test_example_10_1c_table_10_3() -> None:
    """t = 4, s² = 75, δ = 10, CRD: LSD ≤ δ с n = 7, мощность 0.8 с n = 13 (стр. 249)."""
    r = replication_plan(4, "crd", "s2", 75, delta=10, n_max=20)
    s = r.statistics
    assert (s["n_required_lsd"], s["n_required_power"], s["n_recommended"]) == (7, 13, 13)
    rows = {row["n"]: row for row in r.parameters["replication_table"]}
    assert rows[7]["power"] == pytest.approx(0.545, abs=5e-4) and rows[13]["power"] == pytest.approx(0.822, abs=5e-4)
    assert rows == {row["n"]: row for row in replication_table(75, 4, 10, n_max=20)}


def test_unfavorable_scenario_example_10_1a() -> None:
    """s² от 50 до 100 (Example 10.1A): при s² = 100 нужно 17 повторностей вместо 13."""
    r = replication_plan(4, "crd", "s2", 75, variation_worst=100, delta=10, n_max=30)
    assert (r.statistics["s2_worst"], r.statistics["n_recommended_worst"]) == (100, 17)
    assert len(r.parameters["replication_table_worst"]) == 29


@pytest.mark.parametrize("kind, value, mean, s2", [
    ("s2", 75.0, 0.0, 75.0), ("sd", 5.0, 0.0, 25.0), ("cv", 10.0, 60.0, 36.0), ("range", 20.0, 0.0, 25.0)])
def test_background_variation_kinds(kind: str, value: float, mean: float, s2: float) -> None:
    """%CV: σ = CV·среднее/100; размах: σ ≈ (max − min)/4 (стр. 245)."""
    assert background_s2(kind, value, mean) == pytest.approx(s2)


def test_same_numbers_whatever_kind_gives_the_same_s2() -> None:
    a = replication_plan(4, "rcbd", "sd", 5.0, delta=6)
    b = replication_plan(4, "rcbd", "cv", 10.0, mean=50.0, delta=6)
    for ra, rb in zip(a.parameters["replication_table"], b.parameters["replication_table"]):
        assert (ra["sed"], ra["power"]) == pytest.approx((rb["sed"], rb["power"]))
    assert b.statistics["cv_pct"] == pytest.approx(10.0) and "cv_pct" not in a.statistics


@pytest.mark.parametrize("kwargs, code", [
    ({"variation": 0.0, "delta": 10}, "plan_no_variation"),
    ({"variation_kind": "cv", "variation": 10.0, "delta": 10}, "plan_no_variation"),
    ({"variation": 75.0, "delta": 0.0}, "plan_invalid"),
    ({"n_treatments": 1, "variation": 75.0, "delta": 10}, "plan_invalid"),
    ({"design": "latin_square", "n_treatments": 2, "variation": 75.0, "delta": 10}, "plan_invalid"),
])
def test_bad_input_is_refused_with_a_code(kwargs: dict, code: str) -> None:
    r = replication_plan(**kwargs)
    assert [w.code for w in r.warnings] == [code] and not r.parameters.get("replication_table")


def test_latin_square_has_n_equal_t() -> None:
    r = replication_plan(5, "latin_square", "s2", 10.0, delta=5)
    assert [row["n"] for row in r.parameters["replication_table"]] == [5]
    assert r.parameters["replication_table"][0]["df"] == (5 - 1) * (5 - 2)


def test_bridge_runs_without_a_file_and_draws_the_power_curve() -> None:
    from tests.bridge_runner import plots, run, table

    res = run("replication_plan", table("replication_plan"))
    assert res["statistics"]["n_recommended"] == 13
    curve = next(x for x in plots("replication_plan")["extra_scatter"] if x["kind"] == "power_vs_n")
    assert curve["ref"] == [0.8]
