"""core.runner: тот же результат, что путь через шаблон моста, — основа выгрузки в скрипт."""
from __future__ import annotations

import builtins
import json
import math

import pytest

from core.runner import CALLS, run_method
from tests import bridge_runner as br

import bench_methods  # noqa: E402 — путь к tools добавляет bridge_runner
from bench_data import CASES  # noqa: E402


def _same(a, b) -> bool:
    """Равенство словарей результата; NaN равен NaN."""
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


@pytest.mark.parametrize("method", sorted(CASES))
def test_direct_call_equals_bridge(method: str) -> None:
    _, roles, kwargs = CASES[method]
    via_bridge = br.run(method, br.table(method), roles, kwargs)
    table = builtins.__biostat_table
    # Случайный seed (перестановочный ANOVA) повторяется только явно — так же делает выгрузка.
    params = kwargs | ({"seed": via_bridge["seed"]} if via_bridge.get("seed") is not None else {})
    direct = run_method(table, method, roles, params, module=bench_methods.MODULES[method],
                        kind=bench_methods.kind_of(method)).to_dict()
    assert _same(json.loads(json.dumps(direct)), json.loads(json.dumps(via_bridge)))


def test_every_bridge_kind_is_known() -> None:
    kinds = {bench_methods.kind_of(m) for m in bench_methods.MODULES}
    assert kinds <= set(CALLS)


def test_unknown_kind_is_an_error() -> None:
    with pytest.raises(ValueError, match="вид вызова"):
        run_method(None, "one_way_anova", {}, {}, module="core.stats.anova", kind="nope")
