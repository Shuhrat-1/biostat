"""Метод главных компонент (core/stats/pca.py): SVD, знак, правила числа компонент, графики."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core.runner import run_method
from core.stats.pca import principal_components
from core.stats.plotsummary import summary_plots
from core.validation.parser import parse_file

ROOT = Path(__file__).resolve().parents[1]


def _example(name: str):
    d = json.loads((ROOT / "content" / "examples" / f"{name}.json").read_text(encoding="utf-8"))
    return parse_file("\n".join(["\t".join(d["columns"])] + ["\t".join(r) for r in d["rows"]]).encode())


SEEDS = _example("welham_triticum_traits")


def _matrix(table, names):
    return np.array(table.aligned_numeric(names), dtype=float).T


def test_eigenvalues_are_the_correlation_matrix_spectrum_and_sum_to_p() -> None:
    res = principal_components(SEEDS).to_dict()
    names = res["parameters"]["variables"]
    lam = [e["eigenvalue"] for e in res["parameters"]["eigen"]]
    spectrum = np.sort(np.linalg.eigvalsh(np.corrcoef(_matrix(SEEDS, names), rowvar=False)))[::-1]
    assert lam == pytest.approx(spectrum) and sum(lam) == pytest.approx(len(names))
    assert res["parameters"]["eigen"][-1]["cumulative"] == pytest.approx(100)


def test_loadings_are_correlations_with_scores_and_sign_rule_holds() -> None:
    res = principal_components(SEEDS).to_dict()["parameters"]
    x = _matrix(SEEDS, res["variables"])
    pc1 = np.array([s["PC1"] for s in res["scores"]])
    for j, row in enumerate(res["loadings"]):
        assert row["PC1"] == pytest.approx(np.corrcoef(x[:, j], pc1)[0, 1])
    for k in ("PC1", "PC2", "PC3"):
        vec = [v[k] for v in res["eigenvectors"]]
        assert vec[int(np.argmax(np.abs(vec)))] > 0


def test_kaiser_and_broken_stick_rules_on_the_seed_example() -> None:
    res = principal_components(SEEDS).to_dict()
    eig = res["parameters"]["eigen"]
    assert res["statistics"]["n_kaiser"] == 2 and res["statistics"]["n_broken_stick"] == 1
    assert eig[0]["broken_stick"] == pytest.approx(100 * sum(1 / i for i in range(1, 6)) / 5)
    assert [e["stick"] for e in eig] == [True, False, False, False, False]


def test_covariance_scale_and_groups_only_color_points() -> None:
    cov = principal_components(SEEDS, scale="covariance").to_dict()
    names = cov["parameters"]["variables"]
    spectrum = np.sort(np.linalg.eigvalsh(np.cov(_matrix(SEEDS, names), rowvar=False)))[::-1]
    assert [e["eigenvalue"] for e in cov["parameters"]["eigen"]] == pytest.approx(spectrum)
    table = parse_file(b"g;a;b;c\nx;1;2;3\nx;2;1;5\ny;3;5;4\ny;5;4;8\nz;4;7;6\nz;6;9;9\n")
    with_g = run_method(table, "principal_components", {"group": "g"}, {}, module="core.stats.pca",
                        kind="multivariate").to_dict()
    plain = principal_components(table).to_dict()
    assert with_g["parameters"]["eigen"] == plain["parameters"]["eigen"]
    assert [g["group"] for g in with_g["parameters"]["group_scores"]] == ["x", "y", "z"]
    bundle = summary_plots("principal_components", with_g)["pca"]
    assert bundle["groups"] == ["x", "x", "y", "y", "z", "z"] and len(bundle["loadings"]) == 3
    assert bundle["kaiser"] == pytest.approx(1.0)


def test_missing_rows_drop_and_refusals() -> None:
    table = parse_file(b"a;b;c\n1;2;3\n2;;5\n3;5;4\n5;4;8\n4;7;6\n")
    res = principal_components(table).to_dict()
    assert res["n"] == 4 and "missing_dropped" not in [w["code"] for w in res["warnings"]]
    run = run_method(table, "principal_components", {}, {}, module="core.stats.pca", kind="multivariate")
    assert "missing_dropped" in [w.code for w in run.warnings]
    wide = principal_components(parse_file(b"a;b;c;d\n1;2;3;1\n2;3;5;4\n3;5;4;2\n")).to_dict()
    assert "pca_wide" in [w["code"] for w in wide["warnings"]] and len(wide["parameters"]["eigen"]) == 2
    # 0.7 трижды: SD в двойной точности ~1e-16, а не 0 — колонка всё равно постоянная
    flat = principal_components(parse_file(b"a;b;c\n0.7;2;3\n0.7;3;5\n0.7;5;4\n")).to_dict()
    const = [w for w in flat["warnings"] if w["code"] == "pca_constant"]
    assert const and const[0]["params"]["columns"] == "a" and not flat["parameters"].get("eigen")
    one = principal_components(parse_file(b"a;b\n1;2\n2;3\n")).to_dict()
    assert one["warnings"][0]["severity"] == "error"
