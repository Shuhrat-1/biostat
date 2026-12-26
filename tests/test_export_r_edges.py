"""R-скрипт получается у каждого метода и на крайних данных: пропуски, постоянный отклик, группа из одних нулей.

Найдено 25.12.2026: у скрытых SE (None) выгрузка GLM, GLMM и моделей счёта падала с TypeError — весь файл .R не
сохранялся, даже если остальные прогоны были обычными. Все методы на крайних таблицах — tests/test_selfcheck.py.
"""

import pytest

from core.export_r import r_script
from tests import edge_tables as edge
from tests.test_rounding_noise import SPECS, _kinds, _run, _table


def _script(method: str, columns: dict, variant: str, **params: object) -> str:
    result = _run(method, columns, "factorial", variant, **params)
    run = {"method": method, "kind": _kinds()[method], "columns": columns, "result": result,
           "params": edge.settings(SPECS[method])[1] | params}
    return r_script(_table("factorial", variant), None, [run], {}, "ru")


@pytest.mark.parametrize("model", ["poisson", "negbin", "zip"])
def test_a_count_model_with_a_group_of_zeros_has_a_script(model: str) -> None:
    text = _script("count_regression", {"value": "cnt", "factor_a": "A"}, "separated", model=model)
    assert "count_fit" in text and ("lr_p" in text or model != "poisson")
