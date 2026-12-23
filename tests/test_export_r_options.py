"""R-скрипт есть для каждой настройки метода, а не только для настроек по умолчанию.

Настройки берутся из каталога витрины: новая процедура без шаблона уронит тест, а не выйдет в скрипт
строкой «шаблон не повторяет настройки».
"""

import re
from typing import Any

import pytest

from core.export_r import r_script
from core.export_r_texts import RT
from core.runner import run_method
from core.validation.catalog import CATALOG
from tools import r_check

SPEC = {spec.method: spec for spec in CATALOG}
BRIDGE = r_check._BRIDGE.read_text(encoding="utf-8")
CASES = {"rcbd_anova": "h_rcbd", "factorial_anova": "h_factorial", "strip_plot_anova": "h_strip",
         "mean_comparisons": "h_rcbd", "glmm_analysis": "f_glmm"}


def _variants(method: str) -> list[dict[str, Any]]:
    selects = [{p.name: o} for p in SPEC[method].params if p.kind == "select" for o in p.options]
    scales = [{}, {"transform_kind": "ln"}] if any("transform_kind" in v for v in selects) else [{}]
    return [{**scale, **v} for v in selects for scale in scales]


def _export(name: str, method: str, columns: dict[str, str], params: dict[str, Any], kind: str) -> tuple[dict, str]:
    table = r_check._table(r_check.load(name)["columns"])
    module = re.search(rf'\n  {method}: "([\w.]+)"', BRIDGE)[1]
    result = run_method(table, method, columns, params, module=module, kind=kind).to_dict()
    run = {"method": method, "columns": columns, "params": params, "result": result, "label": method}
    return result, r_script(table, None, [run], {}, "ru")


@pytest.mark.parametrize("method", CASES)
def test_every_option_of_the_catalog_has_a_template(method: str) -> None:
    case = r_check.load(CASES[method])
    base = next(r for r in case["runs"] if r["method"] == method)
    checked = 0
    for params in _variants(method):
        control = {"control": "0"} if params.get("procedure") == "dunnett" else {}
        try:
            result, text = _export(CASES[method], method, base["columns"], {**base["params"], **params, **control}, base["kind"])
        except ValueError:
            continue  # недопустимое сочетание настроек: например, связь log у биномиальной модели
        if any(w["severity"] == "error" for w in result["warnings"]):
            continue  # настройка не подходит к данным: logit вне (0, 1)
        assert RT["ru"]["unsupported"] not in text, params
        checked += 1
    assert checked >= 5


def test_a_control_narrows_the_family_in_r_too() -> None:
    """emmeans::pairs поправляет P на все пары; с контролем сравнений t − 1, и поправка другая."""
    columns = {"value": "урожай", "group": "доза", "block": "блок"}
    result, text = _export("h_rcbd", "mean_comparisons", columns, {"procedure": "holm", "control": "0"}, "structured")
    assert len(result["parameters"]["comparisons"]) == 3
    assert "emmeans::" not in text and 'p.adjust(p, "holm")' in text


def test_factorial_contrasts_are_checked_with_their_interactions() -> None:
    columns = {"value": "масса", "factor_a": "вода", "factor_b": "сорт", "factor_c": "свет"}
    _, text = _export("h_factorial", "factorial_anova", columns, {"contrasts": "край: полив vs сухо"}, "structured")
    numbers = r_check.numbers(text, 1)[0]
    assert {"край: SS", "(край).сорт: SS", "(край).свет: SS", "(край).сорт.свет: SS"} <= set(numbers)
    assert "anova(lm(y ~ b * c * z, data = k))" in text
