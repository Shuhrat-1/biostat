"""Ноутбук журнала (core/export_journal.py): прогоны по порядку, вывод в ячейках, сверка с сайтом."""
from __future__ import annotations

import builtins
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from core.export import TEXTS
from core.export_journal import build_journal
from core.validation.parser import parse_file
from tests.test_export import CORE, _site_labels

import bench_methods  # noqa: E402 — путь к tools добавляет bridge_runner через test_export

ROOT = Path(__file__).resolve().parents[1]
COLS = {"value": "урожай", "group": "сорт"}


def _raw() -> bytes:
    ex = json.loads((ROOT / "content/examples/field_trial.json").read_text(encoding="utf-8"))
    text = ";".join(ex["columns"]) + "\n" + "\n".join(";".join(r) for r in ex["rows"]) + "\n"
    return text.encode("cp1251")


def _run(method: str, overrides: dict, notes: list[str], time: str, labels: bool = False) -> dict:
    """Прогон как на сайте и его снимок для журнала."""
    builtins.__biostat_table = parse_file(_raw(), type_overrides=overrides)
    bench_methods.exec_method(method, COLS, {})
    result = builtins.__biostat_last.to_dict()
    return {"method": method, "label": method, "module": bench_methods.MODULES[method],
            "kind": bench_methods.kind_of(method), "columns": COLS, "params": {}, "overrides": overrides,
            "result": result, "labels": _site_labels(result, "ru") if labels else {}, "stat": None,
            "time": time, "notes": notes}


@pytest.fixture(scope="module")
def journal(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[dict]]:
    runs = [_run("one_way_anova", {}, [], "22:04", labels=True),
            _run("kruskal_wallis", {}, ["Тест сменён после результата. Причина: выброс"], "22:06"),
            _run("anova_permutation_test", {"площадь": "categorical"}, [], "22:07"),
            _run("tukey_hsd", {}, ["План: по плану"], "22:08", labels=True)]
    folder = tmp_path_factory.mktemp("journal")
    archive = build_journal(_raw(), runs, {"file": "field_trial.csv", "rows": 18}, CORE, "ru")
    zipfile.ZipFile(io.BytesIO(archive)).extractall(folder)
    return folder, runs


def test_archive_contents(journal) -> None:
    folder, _ = journal
    assert {p.name for p in folder.iterdir()} == {"journal.ipynb", "journal.py", "biostat_core.zip",
                                                  "requirements.txt"}
    assert (folder / "biostat_core.zip").read_bytes() == CORE


def test_script_repeats_every_run_and_matches(journal) -> None:
    folder, runs = journal
    done = subprocess.run([sys.executable, "-I", "journal.py"], cwd=folder, capture_output=True, text=True,
                          encoding="utf-8", timeout=180)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert done.stdout.count(TEXTS["ru"]["ok"]) == len(runs) and TEXTS["ru"]["j_all_ok"] in done.stdout
    assert "Pyarrow" not in done.stderr


def test_journal_script_prints_to_a_windows_pipe(journal) -> None:
    from tests.test_export import WINDOWS_PIPE

    folder, runs = journal
    done = subprocess.run([sys.executable, "-I", "-W", "ignore", "-c", WINDOWS_PIPE, "journal.py"], cwd=folder,
                          capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.count(TEXTS["ru"]["ok"]) == len(runs)


def test_notebook_has_site_output_and_reruns_to_the_same_output(journal) -> None:
    """Вывод в ячейках получен тем же кодом: «Run All» даёт тот же текст."""
    folder, runs = journal
    nb = json.loads((folder / "journal.ipynb").read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert [c["execution_count"] for c in code] == list(range(1, len(code) + 1))
    stored = "".join("".join(o["text"]) for c in code for o in c["outputs"])
    assert stored.count(TEXTS["ru"]["ok"]) == len(runs)
    script = folder / "nb_all.py"
    script.write_text("\n\n".join("".join(c["source"]) for c in code), encoding="utf-8")
    again = subprocess.run([sys.executable, "-I", "-W", "ignore", script.name], cwd=folder, capture_output=True,
                           text=True, encoding="utf-8", timeout=180)
    assert again.returncode == 0 and again.stdout == stored


def test_changed_column_types_get_their_own_table(journal) -> None:
    folder, _ = journal
    nb = json.loads((folder / "journal.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in nb["cells"]]
    assert sum("PARSE_3 = " in s for s in sources) == 1 and not any("PARSE_2 = " in s for s in sources)
    assert any(TEXTS["ru"]["j_types_note"] in s for s in sources)
    assert any("Причина: выброс" in s for s in sources)


def test_permutation_seed_is_repeated(journal) -> None:
    folder, runs = journal
    seed = runs[2]["result"]["seed"]
    assert f"'seed': {seed}" in (folder / "journal.py").read_text(encoding="utf-8")


def test_comparisons_are_labelled_like_the_site(journal) -> None:
    """Попарные сравнения: заголовок и колонки как в блоке сайта, не Comparisons / Group1."""
    folder, _ = journal
    text = (folder / "journal.py").read_text(encoding="utf-8")
    assert "'comparisons': 'Попарные сравнения'" in text and "'group1': 'Группа 1'" in text


def test_planning_journal_without_data(tmp_path: Path) -> None:
    from core.stats.power_plan import replication_plan

    result = replication_plan(4, "crd", "s2", 75, delta=10).to_dict()
    run = {"method": "replication_plan", "label": "plan", "module": "core.stats.power_plan", "kind": "planning",
           "columns": {}, "params": {"n_treatments": 4, "variation": 75.0, "delta": 10.0}, "overrides": {},
           "result": result, "labels": {}, "stat": None, "time": "10:00", "notes": []}
    zipfile.ZipFile(io.BytesIO(build_journal(None, [run], {}, CORE, "en"))).extractall(tmp_path)
    done = subprocess.run([sys.executable, "-I", "journal.py"], cwd=tmp_path, capture_output=True, text=True,
                          encoding="utf-8", timeout=120)
    assert done.returncode == 0 and TEXTS["en"]["j_all_ok"] in done.stdout
    assert "DATA" not in (tmp_path / "journal.py").read_text(encoding="utf-8")
