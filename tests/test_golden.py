"""Эталоны (golden master): числа, подтверждённые R, текущий код повторяет до 1e-6.

Упал — число изменилось. Случайно: ищите причину в правке. Намеренно: `python tools/r_check.py`,
сверка в R, затем `--accept` (порядок — в шапке tools/r_check.py).
"""

from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path

import pytest

from core.export_r import TEMPLATES
from tools import r_check


# k в этих шаблонах бывает и результатом kruskal.test() или списком, а не таблицей данных.
_NOT_COLUMNS = {"statistic", "parameter", "lo"}


@pytest.mark.parametrize("name", r_check.names())
def test_r_script_uses_only_columns_it_has_created(name: str) -> None:
    """k$A вместо k$a остановил R 25.12.2026: колонка таблицы k создаётся в data.frame(…) или присваиванием."""
    code = "\n".join(line for line in r_check.script(name, r_check.load(name)).split("\n") if not line.startswith("#"))
    code = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
    created = set(re.findall(r"\b(\w+)\s*=(?!=)", code)) | set(re.findall(r"\bk\$(\w+)\s*<-", code))
    assert set(re.findall(r"\bk\$(\w+)", code)) - created <= _NOT_COLUMNS


@pytest.mark.parametrize("name", r_check.names())
def test_numbers_confirmed_by_r_have_not_changed(name: str) -> None:
    case = r_check.load(name)
    now = r_check.numbers(r_check.script(name, case), len(case["runs"]))
    changed = [f"прогон {d.run} ({case['runs'][d.run - 1]['method']}), {d.what}: {d.golden!r} → {d.now!r}"
               for d in r_check.differences(case, now)]
    assert not changed, "\n".join(changed[:20])


def test_every_method_has_golden_numbers() -> None:
    covered = {run["method"] for name in r_check.names() for run, found in
               zip(r_check.load(name)["runs"], r_check.load(name)["numbers"]) if found}
    assert covered == set(TEMPLATES)


def test_a_changed_or_missing_number_is_reported() -> None:
    case = {"numbers": [{"F": 5.0, "P": 1e-20, "R²": 0.5}]}
    same = [{"F": (5.0 * (1 + 1e-8), 1e-6), "P": (3e-20, 1e-6), "R²": (0.5, 1e-6)}]
    assert r_check.differences(case, same) == []
    found = r_check.differences(case, [{"F": (5.0001, 1e-2), "P": (1e-20, 1e-6)}])
    assert [(d.what, d.now) for d in found] == [("R²", None)]  # 2e-5 — в пределах допуска 1e-4
    assert [d.what for d in r_check.differences(case, [{**same[0], "F": (5.001, 1e-2)}])] == ["F"]


def test_check_calls_are_read_with_names_and_tolerances() -> None:
    text = ('check(1, "s²", 2.5, sigma(m)^2, tol = 1e-04)\n  check_p(1, "P", 1e-07, p)\n'
            'check_all(2, "SE: ", c("[1]" = 1.5, "a, \\"b\\" = 3" = -2e-3, доза = NaN), z, tol = c("[1]" = 1e-05, доза = 0.1))\n')
    first, second = r_check.numbers(text, 2)
    assert first == {"s²": (2.5, 1e-4), "P": (1e-7, 1e-6)}
    assert second['SE: a, \\"b\\" = 3'] == (-2e-3, 1e-6) and second["SE: [1]"] == (1.5, 1e-5) and "SE: доза" in second
    with pytest.raises(ValueError, match="Не разобран"):
        r_check.numbers('check(1, "F", f(x), y)\n', 1)


def test_only_numbers_confirmed_by_r_are_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Не совпало в R или скрипт правили после сверки — эталон остаётся прежним."""
    golden, folder = tmp_path / "golden", tmp_path / "r-check"
    golden.mkdir(), folder.mkdir()
    names = ["b_ties", "b_small", "b_table"]
    cases = {name: copy.deepcopy(r_check.load(name)) for name in names}
    monkeypatch.setattr(r_check, "GOLDEN", golden)
    rows = ["file\tmd5\tchecks\tmismatches\tr\tdate"]
    for name, bad in zip(names, (0, 1, 0)):
        case = cases[name]
        case["source"], case["numbers"][0] = r_check.PENDING, {**case["numbers"][0], "лишнее": 1.0}
        r_check.save(name, case)
    r_check.build(folder, names)
    for name, bad in zip(names, (0, 1, 0)):
        rows.append(f"{name}.R\t{hashlib.md5((folder / f'{name}.R').read_bytes()).hexdigest()}\t9\t{bad}\t4.4.2\t2026-12-23")
    (folder / r_check.RESULT).write_text("\n".join(rows) + "\n", encoding="utf-8")
    with (folder / "b_table.R").open("a", encoding="utf-8") as file:
        file.write("# правка\n")
    assert r_check.accept(folder) == ["b_ties"]
    assert r_check.load("b_ties")["source"] == "2026-12-23, R 4.4.2" and "лишнее" not in r_check.load("b_ties")["numbers"][0]
    assert all(r_check.load(n)["source"] == r_check.PENDING for n in ("b_small", "b_table"))
