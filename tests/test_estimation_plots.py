"""Estimation plot (Гарднер–Альтман) и raincloud для больших групп."""

from __future__ import annotations

import numpy as np

from core.stats.plotdata import MAX_POINTS, boxplot_data, group_densities
from tests import bridge_runner as br

ROLES = {"value": "y", "group": "g"}


def _two(n1: int = 14, n2: int = 16) -> dict:
    rng = np.random.default_rng(3)
    return {"y": list(np.r_[rng.normal(20, 3, n1), rng.normal(23, 3, n2)].round(2)),
            "g": ["ctrl"] * n1 + ["N80"] * n2}


def test_two_groups_carry_what_the_estimation_plot_needs() -> None:
    br.run("two_sample_t", _two(), roles=ROLES)
    p = br.plots("two_sample_t", roles=ROLES)
    d, box = p["differences"], p["boxplot"]
    assert d["center"] == "mean" and d["title"] == "two" and box["points"]
    # Разность — второе минус первое, как подпись «N80 − ctrl».
    assert abs(d["items"][0]["diff"] - (box["means"][1] - box["means"][0])) < 1e-9
    br.run("mann_whitney", _two(), roles=ROLES)
    assert br.plots("mann_whitney", roles=ROLES)["differences"]["center"] == "median"


def test_density_only_when_points_are_hidden() -> None:
    small = boxplot_data({"a": list(range(20)), "b": list(range(5, 30))})
    assert "points" in small and "density" not in small
    rng = np.random.default_rng(1)
    big = boxplot_data({"a": list(rng.normal(0, 1, MAX_POINTS + 10)), "b": [1.0, 2.0]})
    assert "points" not in big and big["density"][1] == []
    curve = np.array(big["density"][0])
    assert curve[:, 1].max() == 1.0 and curve[0, 0] < curve[-1, 0]


def test_density_peaks_near_the_mode() -> None:
    rng = np.random.default_rng(2)
    (curve,) = group_densities({"a": list(rng.normal(10, 1, 400))}, ["a"])
    peak = max(curve, key=lambda p: p[1])[0]
    assert abs(peak - 10) < 0.5
