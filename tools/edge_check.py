"""Крайние таблицы: метод обязан отвечать в браузере так же, как на компьютере, — или так же отказывать.

Эталоны R (tools/r_check.py) — обычные данные. Отказы только в браузере были на крайних: постоянный отклик, группа из
одних нулей. Здесь сверяется не само число, а исход прогона: отказ, коды предупреждений, сколько чисел пусто и
строится ли R-скрипт. Исходы компьютера — в tests/edge_outcomes.json:

    python tools/edge_check.py            # чем текущий код отличается от записанного
    python tools/edge_check.py --save     # записать исходы текущего кода (после намеренной правки)

В браузере то же делает страница /selfcheck/ (web/src/selfcheck).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.export_r import r_script  # noqa: E402
from core.runner import run_method  # noqa: E402
from core.validation.catalog import CATALOG  # noqa: E402
from core.validation.parser import parse_file  # noqa: E402
from tests import edge_tables as edge  # noqa: E402

OUTCOMES = ROOT / "tests" / "edge_outcomes.json"
VARIANTS = ("normal", "constant", "exact", "collinear", "missing", "no_events", "separated")
SPECS = {s.method: s for s in CATALOG if s.slots}
ZEROS = "группа из нулей"  # маленькие случайные таблицы: на части из них модели счёта отказывали (26.12.2026)
_SEEDS = (1, 5, 8, 9, 12, 13, 14, 16)

Run = tuple[str, str, dict[str, str], dict[str, Any], Any]  # имя прогона, метод, колонки, параметры, таблица


@lru_cache
def _table(variant: str) -> Any:
    return edge.table("factorial", variant)


@lru_cache
def _kinds() -> dict[str, str]:
    """Метод → вид вызова: из эталонов R, там есть каждый метод каталога."""
    cases = (json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "tests" / "golden").glob("*.json"))
    return {run["method"]: run["kind"] for case in cases for run in case["runs"]}


@lru_cache
def _modules() -> dict[str, str]:
    return edge.modules()


def groups() -> list[str]:
    """Что проверяется: методы каталога и таблицы с группой из одних нулей."""
    return [*SPECS, ZEROS]


def runs(group: str) -> Iterator[Run]:
    """Прогоны одного метода по всем крайним таблицам и наборам ролей."""
    if group == ZEROS:
        yield from _zero_runs()
        return
    params = edge.settings(SPECS[group])[1]
    for variant in VARIANTS:
        for i, columns in enumerate(edge.role_sets(SPECS[group])):
            yield f"{variant} {i}", group, columns, params, _table(variant)


def _zero_table(seed: int) -> Any:
    """Два-четыре варианта, в первом (или в двух первых) ни одного события."""
    rng, rows = random.Random(seed), ["A;B;b;k;cnt;tr;x"]
    n_a, n_b, n_r = rng.choice([2, 3, 4]), rng.choice([1, 2]), rng.choice([3, 5])
    zeros = {0} if seed % 3 or n_a < 3 else {0, 1}
    for r in range(n_r):
        for a in range(n_a):
            for b in range(n_b):
                share = 1 / (1 + math.exp(1 - 0.7 * a - 0.4 * b - rng.gauss(0, 0.5)))
                k = sum(rng.random() < share for _ in range(12))
                count = int(rng.expovariate(1 / (3 * math.exp(0.4 * a))))
                k, count = (0, 0) if a in zeros else (k, count)
                rows.append(f"a{a};d{b};b{r};{k};{count};12;{rng.uniform(1, 9):.1f}")
    return parse_file("\n".join(rows).encode(), delimiter=";", decimal=".", has_header=True)


def _zero_runs() -> Iterator[Run]:
    share, count = {"value": "k", "trials": "tr", "factor_a": "A"}, {"value": "cnt", "factor_a": "A"}
    for seed in _SEEDS:
        table = _zero_table(seed)
        for link in ("logit", "probit", "cloglog"):
            yield f"{seed} {link}", "glm_analysis", share, {"link": link}, table
        yield f"{seed} poisson", "glm_analysis", count, {"distribution": "poisson"}, table
        for model in ("poisson", "negbin", "zip"):
            yield f"{seed} {model}", "count_regression", count, {"model": model}, table
        yield f"{seed} glmm", "glmm_analysis", share | {"stratum_1": "b"}, {}, table


def _missing(value: Any) -> int:
    """Сколько чисел ответа пусто."""
    if isinstance(value, dict):
        return sum(_missing(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_missing(v) for v in value)
    return int(value is None or isinstance(value, float) and math.isnan(value))


def outcome(run: Run) -> str:
    """Исход прогона строкой: коды предупреждений и число пустых чисел, отказ или сбой."""
    _, method, columns, params, table = run
    try:
        result = run_method(table, method, columns, dict(params), module=_modules()[method], kind=_kinds()[method]).to_dict()
    except ValueError as error:
        return f"отказ: {error}"[:90]
    except Exception as error:  # noqa: BLE001 — сбой метода и есть то, что ищем
        return f"СБОЙ {type(error).__name__}: {error}"[:160]
    entry = {"method": method, "kind": _kinds()[method], "columns": columns, "params": params, "result": result}
    try:
        script = r_script(table, None, [entry], {}, "ru")
    except Exception as error:  # noqa: BLE001
        return f"СБОЙ R-скрипта, {type(error).__name__}: {error}"[:160]
    if re.search(r"\bNone\b", script):
        return "СБОЙ R-скрипта: None вместо числа"
    codes = ",".join(sorted(w["code"] for w in result["warnings"]))
    return f"пусто {_missing([result['statistics'], result['parameters']])}; {codes}"


def outcomes(group: str) -> dict[str, str]:
    """Имя прогона → исход."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {run[0]: outcome(run) for run in runs(group)}


def check(group: str) -> tuple[int, list[str]]:
    """Число прогонов и отличия от записанных исходов."""
    expected, now = json.loads(OUTCOMES.read_text(encoding="utf-8")).get(group, {}), outcomes(group)
    names = [*now, *(n for n in expected if n not in now)]
    return len(now), [f"{group}, {n}: было «{expected.get(n, '—')}», стало «{now.get(n, '—')}»"
                      for n in names if expected.get(n) != now.get(n)]


def save() -> None:
    """Исходы в JSON: метод — строка на прогон, чтобы git показывал изменения."""
    text = json.dumps({g: outcomes(g) for g in groups()}, ensure_ascii=False, indent=1)
    OUTCOMES.write_text(text + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Исходы методов на крайних таблицах")
    parser.add_argument("--save", action="store_true", help="записать исходы текущего кода")
    if parser.parse_args().save:
        save()
        return 0
    found = [d for g in groups() for d in check(g)[1]]
    print("\n".join(found + [f"Отличий: {len(found)}"]))
    return int(bool(found))


if __name__ == "__main__":
    raise SystemExit(main())
