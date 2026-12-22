"""Выгрузка в скрипт и ноутбук (core/export.py): те же таблица, вызов и числа, что на сайте."""
from __future__ import annotations

import ast
import builtins
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from core.export import TEXTS, build, text_literal
from core.runner import run_method
from core.validation.parser import parse_file
from tests import bridge_runner as br

import bench_methods  # noqa: E402 — путь к tools добавляет bridge_runner
from bench_data import CASES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CORE = (ROOT / "web/public/core/core.zip").read_bytes()
# По методу на каждый вид вызова, перестановки (seed) и планирование — запуск отдельным процессом.
E2E = ("one_way_anova", "two_sample_t", "rcbd_anova", "gge_biplot", "contingency_test",
       "multiple_regression", "simple_linear_regression", "paired_t", "one_sample_t",
       "describe_all", "anova_permutation_test", "sampling_scheme_power")


def _export(method: str, raw: bytes | None = None, lang: str = "ru",
            roles: dict | None = None) -> tuple[dict, dict[str, bytes]]:
    """Расчёт как на сайте и архив выгрузки: (результат, файлы архива)."""
    _, case_roles, kwargs = CASES[method]
    roles = roles or case_roles
    raw = raw if raw is not None else br.to_csv(br.table(method))
    builtins.__biostat_table = parse_file(raw)
    builtins.__biostat_last = None
    bench_methods.exec_method(method, roles, kwargs)
    result = builtins.__biostat_last.to_dict()
    kind = bench_methods.kind_of(method)
    run = {"method": method, "label": method, "module": bench_methods.MODULES[method], "kind": kind,
           "columns": roles, "params": kwargs, "file": "data.csv", "computed_at": "2026-12-13T17:40"}
    planning = kind == "planning"
    archive = build(None if planning else builtins.__biostat_table, None if planning else raw,
                    result, run, CORE, lang)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        return result, {n: z.read(n) for n in z.namelist()}


def _constants(script: str) -> dict:
    """Литералы DATA, PARSE, METHOD, MODULE, KIND, COLUMNS, PARAMS, EXPECTED из скрипта."""
    out = {}
    for node in ast.parse(script).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id.isupper():
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


HINTS = ("issues", "likely_categorical")  # подсказки о типе: при явном типе их нет


def _table_view(table) -> dict:
    d = table.to_dict()
    profiles = [{k: v for k, v in p.items() if k not in HINTS} for p in d["profiles"]]
    return {"profiles": profiles, **{k: d[k] for k in ("header", "n_rows", "preview_rows") if k in d}}


@pytest.mark.parametrize("method", sorted(CASES))
def test_script_rereads_the_table_and_reproduces_the_numbers(method: str) -> None:
    result, files = _export(method)
    c = _constants(files["analysis.py"].decode("utf-8"))
    table = None if c["DATA"] is None else parse_file(c["DATA"].encode("utf-8"), **c["PARSE"])
    if table is not None:
        assert _table_view(table) == _table_view(builtins.__biostat_table)
    again = run_method(table, c["METHOD"], c["COLUMNS"], c["PARAMS"], module=c["MODULE"], kind=c["KIND"])
    got = {"p_value": again.p_value, "n": again.n, **again.statistics}
    assert c["EXPECTED"] and all(got[k] == pytest.approx(v, rel=1e-9) for k, v in c["EXPECTED"].items())


@pytest.mark.parametrize("method", E2E)
def test_exported_script_runs_and_matches(method: str, tmp_path: Path) -> None:
    _, files = _export(method)
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    done = subprocess.run([sys.executable, "-I", "-W", "ignore", "analysis.py"], cwd=tmp_path,
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert TEXTS["ru"]["ok"] in done.stdout


def test_notebook_cells_run_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ячейки ноутбука по порядку в одном пространстве имён — как «Run All»."""
    _, files = _export("rcbd_anova", lang="en")
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    code = "\n\n".join("".join(cell["source"]) for cell in json.loads(files["analysis.ipynb"])["cells"]
                       if cell["cell_type"] == "code")
    runner = tmp_path / "nb.py"
    runner.write_text(code + "\nassert check(result, EXPECTED)\n", encoding="utf-8")
    done = subprocess.run([sys.executable, "-I", "-W", "ignore", "nb.py"], cwd=tmp_path,
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert TEXTS["en"]["ok"] in done.stdout


def test_cp1251_file_with_decimal_comma_is_embedded_as_text() -> None:
    """Файл в cp1251 с «;» и десятичной запятой: текст в скрипте, чтение — как на сайте."""
    raw = "сорт;урожай\n" + "".join(f"{g};{v}\n" for g in ("пшеница", "ячмень", "овёс")
                                     for v in ("5,2", "4,9", "5,5", "5,1"))
    _, files = _export("one_way_anova", raw=raw.encode("cp1251"), roles={"value": "урожай", "group": "сорт"})
    c = _constants(files["analysis.py"].decode("utf-8"))
    assert c["DATA"] == raw and c["PARSE"]["decimal"] == "," and c["PARSE"]["delimiter"] == ";"


def test_seed_of_permutations_is_written() -> None:
    result, files = _export("anova_permutation_test")
    assert _constants(files["analysis.py"].decode("utf-8"))["PARAMS"]["seed"] == result["seed"]


@pytest.mark.parametrize("text", ['a\\b\n', 'x """ y\n', "no newline", "\\\n", '"""', ""])
def test_text_literal_round_trip(text: str) -> None:
    assert ast.literal_eval(text_literal(text)) == text


def test_archive_contents_and_core_bytes() -> None:
    _, files = _export("one_way_anova")
    assert set(files) == {"analysis.py", "analysis.ipynb", "biostat_core.zip", "requirements.txt"}
    assert files["biostat_core.zip"] == CORE
    assert "numpy==" in files["requirements.txt"].decode() and "statsmodels==" in files["requirements.txt"].decode()


def test_texts_have_the_same_keys_and_english_has_no_cyrillic() -> None:
    assert TEXTS["ru"].keys() == TEXTS["en"].keys() == TEXTS["pt"].keys()
    _, files = _export("one_way_anova", lang="en")
    script = files["analysis.py"].decode("utf-8")  # данные bench — латиница
    assert not any("а" <= ch <= "я" or "А" <= ch <= "Я" for ch in script)


WINDOWS_PIPE = ("import runpy, sys; sys.stdout.reconfigure(encoding='cp1252', errors='strict'); "
                "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")


@pytest.mark.parametrize("lang", ["ru", "en", "pt"])
def test_script_prints_to_a_windows_pipe(lang: str, tmp_path: Path) -> None:
    """Windows: вывод в файл или другую программу идёт в cp1252, и кириллица обрывала скрипт
    (18 падений у владельца 22.12.2026). Скрипт сам переводит вывод в UTF-8; здесь cp1252 изображён."""
    _, files = _export("rcbd_anova", lang=lang)
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    done = subprocess.run([sys.executable, "-I", "-W", "ignore", "-c", WINDOWS_PIPE, "analysis.py"], cwd=tmp_path,
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert TEXTS[lang]["ok"] in done.stdout


def test_no_pyarrow_deprecation_noise(tmp_path: Path) -> None:
    """Без -W ignore: в stderr нет предупреждения pandas 2.2 о pyarrow (видел владелец на Windows)."""
    _, files = _export("one_way_anova")
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    done = subprocess.run([sys.executable, "-I", "analysis.py"], cwd=tmp_path,
                          capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0 and "Pyarrow" not in done.stderr, done.stderr[-1500:]


def _site_labels(result: dict, lang: str) -> dict:
    """Подписи, которые кнопка передаёт в выгрузку: scriptLabels из web/src/resultExport.ts."""
    import shutil
    import tempfile

    exe, esbuild = shutil.which("node"), ROOT / "web/node_modules/esbuild"
    if not exe or not esbuild.exists():
        pytest.skip("нужны node и web/node_modules")
    tmp = Path(tempfile.mkdtemp())
    entry = tmp / "entry.ts"
    entry.write_text(f'export {{ scriptLabels }} from {json.dumps(str(ROOT / "web/src/resultExport.ts"))};\n'
                     f'export {{ translator }} from {json.dumps(str(ROOT / "web/src/i18n.tsx"))};\n',
                     encoding="utf-8")
    (tmp / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    bundle = tmp / "labels.mjs"
    script = f"""
const fs = require("fs");
require({json.dumps(str(esbuild))}).buildSync({{ entryPoints: [{json.dumps(str(entry))}], bundle: true,
  format: "esm", platform: "node", outfile: {json.dumps(str(bundle))}, logLevel: "error",
  nodePaths: [{json.dumps(str(ROOT / "web/node_modules"))}] }});
import({json.dumps(bundle.as_uri())}).then((m) => {{
  const r = JSON.parse(fs.readFileSync({json.dumps(str(tmp / "result.json"))}, "utf8"));
  process.stdout.write(JSON.stringify(m.scriptLabels(r, m.translator({json.dumps(lang)}), {json.dumps(lang)})));
}});"""
    out = subprocess.run([exe, "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


@pytest.mark.parametrize("lang, title, terms", [
    ("ru", "Таблица ANOVA", ["Между группами", "Внутри групп", "Всего"]),
    ("en", "ANOVA table", ["Between groups", "Within groups", "Total"]),
])
def test_tables_and_terms_are_labelled_like_the_site(lang: str, title: str, terms: list[str],
                                                      tmp_path: Path) -> None:
    """Владелец: «anova_table» и Between/Within/Total в выводе скрипта — подписи как на сайте."""
    _, roles, kwargs = CASES["one_way_anova"]
    raw = br.to_csv(br.table("one_way_anova"))
    builtins.__biostat_table = parse_file(raw)
    bench_methods.exec_method("one_way_anova", roles, kwargs)
    result = builtins.__biostat_last.to_dict()
    run = {"method": "one_way_anova", "label": "ANOVA", "module": bench_methods.MODULES["one_way_anova"],
           "kind": "many_groups", "columns": roles, "params": kwargs, "file": "d.csv", "computed_at": "x",
           "labels": _site_labels(result, lang)}
    archive = build(builtins.__biostat_table, raw, result, run, CORE, lang)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        z.extractall(tmp_path)
    out = subprocess.run([sys.executable, "-I", "analysis.py"], cwd=tmp_path, capture_output=True,
                         text=True, encoding="utf-8", timeout=120).stdout
    assert title in out and "anova_table" not in out
    assert all(term in out for term in terms) and "Between " not in out.replace("Between groups", "")
    assert TEXTS[lang]["ok"] in out


@pytest.mark.parametrize("lang, phrase", [("en", "yes"), ("pt", "yes")])
def test_warnings_are_printed_in_the_language_of_the_site(lang: str, phrase: str, tmp_path: Path) -> None:
    """Найдено 22.12.2026: в английской и португальской выгрузке замечания печатались по-русски."""
    roles, kwargs = {"response": "yn"}, {}
    raw = br.to_csv(br.table("one_proportion"))
    builtins.__biostat_table = parse_file(raw)
    bench_methods.exec_method("one_proportion", roles, kwargs)
    result = builtins.__biostat_last.to_dict()
    assert any(w["params"] for w in result["warnings"])
    run = {"method": "one_proportion", "label": "r", "module": bench_methods.MODULES["one_proportion"], "kind": "categorical",
           "columns": roles, "params": kwargs, "file": "d.csv", "computed_at": "x", "labels": _site_labels(result, lang)}
    with zipfile.ZipFile(io.BytesIO(build(builtins.__biostat_table, raw, result, run, CORE, lang))) as z:
        z.extractall(tmp_path)
    done = subprocess.run([sys.executable, "-I", "analysis.py"], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=120)
    notes = [line for line in done.stdout.splitlines() if line.startswith("[")]
    assert len(notes) == len(result["warnings"]) and not re.search("[А-Яа-я]", "".join(notes))
    assert any(phrase in line for line in notes) and not re.search(r"\{\w+\}", "".join(notes))
