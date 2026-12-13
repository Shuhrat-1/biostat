"""Множественная регрессия: стандартизованные β, частные остатки, VIF на графиках."""

from __future__ import annotations

import numpy as np

from tests import bridge_runner as br

ROLES = {"y": "y"}


def _data(seed: int = 4, n: int = 80) -> dict:
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, 10, n)
    x2 = 0.8 * x1 + rng.normal(0, 1.2, n)
    x3 = rng.uniform(0, 5, n)
    y = 2 + 0.5 * x1 + 0.3 * x2 + 0.25 * (x3 - 2.5) ** 2 + rng.normal(0, 1, n)
    return {"y": list(y), "N": list(x1), "P": list(x2), "K": list(x3)}


def _plots() -> tuple[dict, dict, dict]:
    cols = _data()
    res = br.run("multiple_regression", cols, roles=ROLES, kwargs={"variables": "N, P, K"})
    return cols, res, br.plots("multiple_regression", roles=ROLES)


def test_standardized_coefficients() -> None:
    cols, res, plots = _plots()
    est = {e["name"]: e for e in res["estimates"]}
    sd_y = np.std(cols["y"], ddof=1)
    for it in plots["coefficients"]["items"]:
        k = np.std(cols[it["label"]], ddof=1) / sd_y
        assert abs(it["diff"] - est[it["label"]]["value"] * k) < 1e-9
        assert it["lower"] < it["diff"] < it["upper"]
    assert [it["label"] for it in plots["coefficients"]["items"]] == ["N", "P", "K"]


def test_partial_residuals_show_the_curvature() -> None:
    _, _, plots = _plots()
    k = next(p for p in plots["partial_residuals"] if p["name"] == "K")
    curve = np.array(k["smooth"])
    ends = (curve[0, 1] + curve[-1, 1]) / 2
    mid = curve[np.argmin(abs(curve[:, 0] - 2.5)), 1]
    assert ends - mid > 0.8  # U-образная связь видна, прямая её не передаёт
    pts = np.array(k["points"])
    assert abs(np.polyfit(pts[:, 0], pts[:, 1], 1)[0] - k["slope"]) < 1e-6


def test_vif_matches_the_table() -> None:
    _, res, plots = _plots()
    table = {v["variable"]: v["vif"] for v in res["parameters"]["vif"]}
    assert {v["name"]: v["vif"] for v in plots["vif"]} == table
    assert table["N"] > 3 > table["K"]
