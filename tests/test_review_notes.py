"""Замечания ревью: понятные отказы, имена колонок, сдвиг ковариаты, страты в выгрузке."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from core.runner import run_method
from core.stats.ancova import blocked_regression
from core.stats.counts import _boundary_p, count_regression
from core.stats.glm import glm_analysis
from core.stats.multiple_regression import model_cross_validation
from core.stats.regression_checks import regression_cross_validation
from core.stats.sampling import sampling_scheme_power
from core.validation.parser import parse_file
from tests.test_result_text import _bundled

RNG = np.random.default_rng(11)
ROOT = Path(__file__).resolve().parents[1]


def _codes(res) -> list[str]:
    return [w.code for w in res.warnings]


def _table(**cols):
    rows = "\n".join(";".join(map(str, row)) for row in zip(*cols.values()))
    return parse_file((";".join(cols) + "\n" + rows + "\n").encode())


def test_a_failed_response_of_the_batch_says_why() -> None:
    """Строка отклика была пустой без объяснения; причина — в params, сайт переводит её сам."""
    g = np.repeat(["a", "b", "c"], 6)
    res = run_method(_table(g=g, y=RNG.normal(size=18).round(3), k=[5] * 18), "batch_group_comparison", {"group": "g"},
                     {"responses": "y\nk"}, "core.stats.batch", "batch")
    note = next(w for w in res.warnings if w.code == "batch_response_failed")
    assert note.params["response"] == "k" and note.params["why"]
    out = subprocess.run([shutil.which("node"), "--input-type=module", "-e",
                          f"const m = await import({json.dumps(_bundled('coreMessages.tsx'))}); console.log(JSON.stringify("
                          f"['ru', 'en', 'pt'].map((l) => m.translateMessage({json.dumps({'code': note.code, 'message': note.message, 'params': note.params})}, l))))"],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    for text, head in zip(json.loads(out), ("строка пустая. ", "the row is empty. ", "a linha fica vazia. ")):
        assert len(text.split(head)[1]) > 15 and "{" not in text


@pytest.mark.parametrize("scheme", ["loo", "kfold"])
def test_cross_validation_refuses_a_training_part_without_variation(scheme: str) -> None:
    """x всюду 5 и один раз 6: без этой строки наклона нет, а прогноз всё равно печатался."""
    x, y = [5.0] * 19 + [6.0], RNG.normal(size=20).tolist()
    for res in (regression_cross_validation(x, y, scheme=scheme), model_cross_validation(y, {"x": x}, models="x", scheme=scheme)):
        assert _codes(res)[-1] == "cv_train_degenerate" and not res.statistics
    assert "cv_train_degenerate" not in _codes(regression_cross_validation(np.arange(20.0), y, scheme=scheme))


@pytest.mark.parametrize("name", ["Residual", "Block"])
def test_a_factor_named_like_a_row_of_the_table_is_refused(name: str) -> None:
    """Такой фактор терял F и P или ронял расчёт; колонка блоков «Block» — обычное дело."""
    a, b, blk = np.tile(["1", "2"], 12), np.tile(np.repeat(["1", "2"], 2), 6), np.repeat([f"b{i}" for i in range(6)], 4)
    y = RNG.normal(size=24).round(3)

    def run(**names: str):
        cols = {names["a"]: a, "B": b, names["block"]: blk, "y": y}
        return run_method(_table(**cols), "factorial_anova", {"value": "y", "factor_a": names["a"], "factor_b": "B", "block": names["block"]},
                          {}, "core.stats.factorial", "structured")

    assert _codes(run(a=name, block="rep")) == ["reserved_name"]
    fine = run(a="A", block="Block")
    assert "reserved_name" not in _codes(fine) and fine.statistics["F_A"] > 0


@pytest.mark.parametrize("family", [("poisson", "log"), ("gamma", "log")])
def test_a_shifted_covariate_does_not_break_convergence(family: tuple[str, str]) -> None:
    """Год или высота (тысячи) рядом с [1]: гамма-модель ложно писала «не сошлось»."""
    x = RNG.uniform(0, 10, 40).round(2)
    y = np.exp(1 + 0.1 * x) * RNG.gamma(8, 1 / 8, 40)
    y = np.round(y) if family[0] == "poisson" else y
    base, moved = (glm_analysis(y.tolist(), covariate=(x + s).tolist(), distribution=family[0], link=family[1]) for s in (0, 1e6))
    assert "glm_not_converged" not in _codes(moved)
    rows = [r.parameters["parameter_tests"][-1] for r in (base, moved)]
    assert rows[1]["estimate"] == pytest.approx(rows[0]["estimate"], rel=1e-5)
    assert rows[1]["se"] == pytest.approx(rows[0]["se"], rel=1e-5)


def test_close_values_of_x_stay_different_levels() -> None:
    """10001.23 и 10001.2 сливались в один уровень x: неадекватность считалась по чужим повторам."""
    x = np.tile([1.21, 1.23, 1.29, 1.34, 5.0, 9.0], 4)
    block, y = np.repeat(["a", "b", "c", "d"], 6).tolist(), (x + RNG.normal(size=24)).tolist()
    base, moved = (blocked_regression(y, (x + s).tolist(), block) for s in (0, 10_000))
    for key in ("F_lack_of_fit", "p_lack_of_fit", "ms_resid", "df_resid"):
        assert moved.statistics[key] == pytest.approx(base.statistics[key], rel=1e-6)


def test_two_parameters_on_the_boundary_use_a_mixture() -> None:
    """ZINB против Пуассона: α и π на границе вместе, половина χ²₂ — не то распределение."""
    pois = {"x": np.ones((50, 1)), "beta": np.array([0.4]), "off": None}
    one = _boundary_p({"df": 1, "lr": 3.0, "p": stats.chi2.sf(3.0, 1)}, pois)
    two = _boundary_p({"df": 2, "lr": 3.0, "p": stats.chi2.sf(3.0, 2)}, pois)
    assert one == pytest.approx(stats.chi2.sf(3.0, 1) / 2)
    assert one < two < one + 0.25 * stats.chi2.sf(3.0, 2)
    y = np.where(RNG.random(200) < 0.4, 0, RNG.negative_binomial(2, 0.3, 200))
    res = count_regression(y.tolist(), factor_a=["a", "b"] * 100, model="zinb")
    assert 0 <= res.statistics["p_vs_poisson"] < 0.001


def test_information_of_the_boundary_parameters_by_simulation() -> None:
    """Дисперсии и ковариация вкладов α и π при пуассоновском распределении (с поправкой на μ)."""
    mu, y = 1.4, RNG.poisson(1.4, 400_000)
    a, p = ((y - mu) ** 2 - y) / 2, (y == 0) * np.exp(mu) - 1
    a, p = (v - np.cov(v, y)[0, 1] / mu * (y - mu) for v in (a, p))
    cov = np.cov(a, p)
    assert cov[0, 0] == pytest.approx(mu ** 2 / 2, rel=0.03) and cov[0, 1] == pytest.approx(mu ** 2 / 2, rel=0.03)
    assert cov[1, 1] == pytest.approx(np.exp(mu) - 1 - mu, rel=0.03)


def test_a_plan_without_data_has_no_sample_size() -> None:
    """Под результатом стояло «n = 3» — число схем."""
    assert sampling_scheme_power("Block=1; Plot=2; Sample=3", "4 5 2; 4 6 1; 4 8 1", 2.0).n is None


def test_every_stratum_has_a_name_in_every_language() -> None:
    texts = (ROOT / "web" / "src" / "i18n.tsx").read_text(encoding="utf-8")
    source = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "core" / "stats").glob("*.py")))
    found = set(re.findall(r'"stratum": "(\w+)"', source)) | set(re.findall(r'(?<!_f)_(?:line|row)\((?:[^,()]|\([^()]*\))+, "(\w+)"', source))
    assert {"unit", "block", "residual", "within_term"} <= found
    assert [n for n in sorted(found) if texts.count(f'"anova.stratum.{n}"') != 3] == []
