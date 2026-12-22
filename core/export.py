"""Выгрузка расчёта в скрипт и ноутбук: тот же файл, то же ядро, тот же вызов, что на сайте.

Архив: ``analysis.py``, ``analysis.ipynb``, ``biostat_core.zip`` (байты ядра сайта),
``requirements.txt`` (версии пакетов среды сайта). Данные — текст загруженного файла внутри
скрипта; настройки чтения — как их определил сайт, с типом каждой колонки. В конце скрипт
сверяет свои числа с числами сайта (``EXPECTED``).
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from typing import Any

from core.export_texts import TEXTS

SITE = "https://biostat.app"
PACKAGES = ("numpy", "scipy", "pandas", "statsmodels", "charset-normalizer")
CORE_NAME = "biostat_core.zip"


@dataclass
class ExportSpec:
    """Всё, что нужно для воспроизведения одного прогона."""

    method: str
    label: str
    module: str
    kind: str
    columns: dict[str, str]
    params: dict[str, Any]
    data: str | None              # текст файла; None — планирование без данных
    file_name: str
    file_sha256: str
    parse: dict[str, Any]
    expected: dict[str, float]
    versions: dict[str, str]
    core_sha256: str
    computed_at: str
    rows: int = 0
    lang: str = "ru"
    seed: int | None = None
    labels: dict[str, dict[str, str]] | None = None  # подписи сайта, виды — LABEL_KINDS


# --- Из состояния сайта --------------------------------------------------------


def parse_settings(table: Any) -> dict[str, Any]:
    """Как сайт прочитал файл: разделитель, десятичный знак, заголовок и тип каждой колонки.

    Текст встраивается в UTF-8, поэтому кодировка в настройки не входит.
    """
    d = table.dialect
    return {"delimiter": d.delimiter, "decimal": d.decimal, "has_header": bool(d.has_header),
            "type_overrides": {p.name: p.detected_type.value for p in table.profiles}}


def file_text(raw: bytes, encoding: str) -> str:
    """Текст файла в той кодировке, в которой его прочитал сайт; BOM убирается."""
    return raw.decode(encoding or "utf-8", errors="replace").lstrip("﻿")


def expected_numbers(result: dict[str, Any]) -> dict[str, float]:
    """P, n и все конечные числовые статистики результата — эталон сверки."""
    out: dict[str, float] = {}
    for key in ("p_value", "n"):
        if _number(result.get(key)):
            out[key] = result[key]
    out |= {k: v for k, v in (result.get("statistics") or {}).items() if _number(v)}
    return out


def _number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def runtime_versions() -> dict[str, str]:
    """Версии Python, Pyodide (если есть) и пакетов расчёта."""
    import importlib.metadata as md
    import sys

    out = {"python": ".".join(map(str, sys.version_info[:3]))}
    try:
        import pyodide  # type: ignore[import-not-found]

        out["pyodide"] = pyodide.__version__
    except ImportError:
        pass
    for name in PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    return out


def page_url(method: str, lang: str) -> str:
    """Страница метода на языке интерфейса (английский — без префикса)."""
    return f"{SITE}/{'' if lang == 'en' else lang + '/'}methods/{method}/"


# --- Код скрипта ------------------------------------------------------------------


def text_literal(text: str) -> str:
    """Многострочный литерал Python, читаемый как исходный файл (\\ и \"\"\" экранированы)."""
    body = text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    return '"""\\\n' + body + ('' if body.endswith("\n") else "\\\n") + '"""'


def dict_literal(obj: dict[str, Any], indent: int = 4) -> str:
    """Словарь по строке на ключ; вложенные словари — так же, с отступом."""
    if not obj:
        return "{}"
    pad = " " * indent
    rows = [f"{pad}{k!r}: {dict_literal(v, indent + 4) if isinstance(v, dict) else repr(v)},"
            for k, v in obj.items()]
    return "{\n" + "\n".join(rows) + "\n" + " " * (indent - 4) + "}"


def _header(spec: ExportSpec) -> str:
    t, v = TEXTS[spec.lang], spec.versions
    env = ", ".join(f"{k} {v[k]}" for k in PACKAGES if k in v and k != "charset-normalizer")
    runtime = (f"Pyodide {v['pyodide']} — " if "pyodide" in v else "") + f"Python {v.get('python', '?')}"
    data = (t["no_data"] if spec.data is None else
            f"{spec.file_name} — {spec.rows} {t['lines']}, SHA-256 {spec.file_sha256[:16]}…")
    return "\n".join([
        f"BioStat — {t['title']}",
        f"{t['method']}: {spec.label} ({spec.method})",
        f"{' ' * len(t['method'])}  {page_url(spec.method, spec.lang)}",
        f"{t['data']}: {data}",
        f"{t['core']}: {CORE_NAME}, SHA-256 {spec.core_sha256[:16]}…",
        f"{t['env']}: {runtime}; {env}",
        f"{t['computed']}: {spec.computed_at}",
    ])


def _blocks(spec: ExportSpec) -> dict[str, str]:
    """Блоки кода — общие для скрипта и ноутбука."""
    t = TEXTS[spec.lang]
    params = dict(spec.params) | ({"seed": spec.seed} if spec.seed is not None else {})
    data = "DATA = None  # " + t["no_data"] if spec.data is None else (
        f"# {t['data_comment']} (SHA-256 {spec.file_sha256[:16]}…)\nDATA = {text_literal(spec.data)}\n\n"
        f"# {t['parse_comment']}\nPARSE = {dict_literal(spec.parse)}")
    return {
        "data": data,
        "call": (f"METHOD = {spec.method!r}\nMODULE = {spec.module!r}  # {t['module_comment']}\n"
                 f"KIND = {spec.kind!r}  # {t['kind_comment']}\n"
                 f"COLUMNS = {dict_literal(spec.columns)}  # {t['columns_comment']}\n"
                 f"PARAMS = {dict_literal(params)}"
                 + (f"  # {t['seed_comment']}" if spec.seed is not None else "")),
        "expected": f"# {t['expected_comment']}\nEXPECTED = {dict_literal(spec.expected)}",
        "labels": f"# {t['labels_comment']}\nLABELS = {dict_literal(_labels(spec.labels))}",
        "funcs": FUNCS.format(**t),
        "load": "table = None" if spec.data is None else 'table = parse_file(DATA.encode("utf-8"), **PARSE)',
    }


LABEL_KINDS = ("tables", "columns", "terms", "statistics", "messages")


def _labels(labels: dict[str, dict[str, str]] | None) -> dict[str, dict[str, str]]:
    """Подписи по видам; подписи, равные ключу, не нужны."""
    src = labels or {}
    return {kind: {k: v for k, v in (src.get(kind) or {}).items() if v and v != k} for kind in LABEL_KINDS}


SETUP = '''import re
import sys
import warnings
from pathlib import Path

HERE = {here}
sys.path.insert(0, str(HERE / "{core}"))  # {core_comment}

# {stdout_comment}
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# {pyarrow_comment}
warnings.filterwarnings("ignore", message=r"(?s).*Pyarrow will become a required dependency",
                        category=DeprecationWarning)
import pandas as pd
from core.runner import run_method
from core.validation.parser import parse_file'''

FUNCS = '''def label(kind: str, key) -> str:
    """{label_doc}"""
    return LABELS[kind].get(key, key)


def message(warning) -> str:
    """{message_doc}"""
    text = LABELS["messages"].get(warning.code, warning.message)
    return re.sub(r"\\{{(\\w+)\\}}", lambda m: str(warning.params.get(m[1], m[0])), text)


def show(result) -> None:
    """{show_doc}"""
    print(f"P = {{result.p_value}}, n = {{result.n}}")
    stats = pd.Series(result.statistics, dtype=object)
    print(stats.rename(index=lambda k: label("statistics", k)).to_string(), end="\\n\\n")
    for w in result.warnings:
        print(f"[{{w.severity.value}}] {{message(w)}}")
    for name, rows in result.parameters.items():
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            table = pd.DataFrame(rows)
            if "term" in table:
                table["term"] = table["term"].map(lambda x: label("terms", x))
            table = table.rename(columns=lambda c: label("columns", c))
            print(f"\\n{{label('tables', name)}}\\n" + table.to_string(index=False))


def check(result, expected: dict, rtol: float = 1e-9) -> bool:
    """{check_doc}"""
    got = {{"p_value": result.p_value, "n": result.n, **result.statistics}}
    bad = {{k: (got.get(k), v) for k, v in expected.items()
           if not abs(got.get(k, float("nan")) - v) <= rtol * max(1.0, abs(v))}}
    print("\\n{ok}" if not bad else f"\\n{bad_msg} {{bad}}")
    return not bad'''

MAIN = '''def main() -> bool:
    {load}
    result = run_method(table, METHOD, COLUMNS, PARAMS, module=MODULE, kind=KIND)
    show(result)
    return check(result, EXPECTED)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)'''


def script(spec: ExportSpec) -> str:
    """Текст analysis.py."""
    t, b = TEXTS[spec.lang], _blocks(spec)
    setup = SETUP.format(here="Path(__file__).resolve().parent", core=CORE_NAME, core_comment=t["core_comment"],
                         pyarrow_comment=t["pyarrow_comment"], stdout_comment=t["stdout_comment"])
    doc = f'r"""{_header(spec)}\n\n{t["run_help"]}\n"""'
    parts = [doc, setup, b["data"], b["call"], b["expected"], b["labels"], "\n" + b["funcs"],
             "\n" + MAIN.format(load=b["load"])]
    return "\n\n".join(parts) + "\n"


def notebook(spec: ExportSpec) -> str:
    """Текст analysis.ipynb: те же блоки по ячейкам."""
    t, b = TEXTS[spec.lang], _blocks(spec)
    head = _header(spec).splitlines()
    setup = SETUP.format(here="Path.cwd()", core=CORE_NAME, core_comment=t["core_comment"],
                         pyarrow_comment=t["pyarrow_comment"], stdout_comment=t["stdout_comment"])
    cells = [_md(f"# {head[0]}\n\n```\n" + "\n".join(head[1:]) + f"\n```\n\n{t['nb_setup']}"),
             _code(setup), _md(f"## {t['nb_data']}"), _code(b["data"] + "\n\n" + b["load"]),
             _md(f"## {t['nb_run']}"),
             _code(b["call"] + "\n\nresult = run_method(table, METHOD, COLUMNS, PARAMS, module=MODULE, kind=KIND)"),
             _code(b["labels"] + "\n\n\n" + b["funcs"] + "\n\nshow(result)"), _md(f"## {t['nb_check']}"),
             _code(b["expected"] + "\n\ncheck(result, EXPECTED)")]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(nb, ensure_ascii=False, indent=1) + "\n"


def _md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def _code(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


def requirements(spec: ExportSpec) -> str:
    """Точные версии пакетов среды сайта."""
    return requirements_text(spec.versions, spec.lang)


def requirements_text(versions: dict[str, str], lang: str) -> str:
    """requirements.txt: версии пакетов среды, в которой считал сайт."""
    pins = [f"{k}=={versions[k]}" for k in PACKAGES if k in versions]
    return f"# {TEXTS[lang]['req_comment']}\n" + "\n".join(pins) + "\n"


def bundle(spec: ExportSpec, core: bytes) -> bytes:
    """ZIP: скрипт, ноутбук, ядро, требования."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("analysis.py", script(spec))
        z.writestr("analysis.ipynb", notebook(spec))
        z.writestr(CORE_NAME, core)
        z.writestr("requirements.txt", requirements(spec))
    return buf.getvalue()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(table: Any, raw: bytes | None, result: dict[str, Any], run: dict[str, Any],
          core: bytes, lang: str = "ru") -> bytes:
    """Архив выгрузки по состоянию сайта.

    ``run`` — запись прогона: method, label, module, kind, columns, params, file, computed_at.
    ``table`` и ``raw`` — None у планирования без файла.
    """
    has_data = table is not None and raw is not None
    spec = ExportSpec(
        method=run["method"], label=run.get("label") or run["method"], module=run["module"],
        kind=run["kind"], columns=dict(run.get("columns") or {}), params=dict(run.get("params") or {}),
        data=file_text(raw, table.dialect.encoding) if has_data else None,
        file_name=run.get("file") or "data.csv", file_sha256=sha256(raw) if has_data else "",
        parse=parse_settings(table) if has_data else {}, expected=expected_numbers(result),
        versions=runtime_versions(), core_sha256=sha256(core), computed_at=run.get("computed_at", ""),
        rows=table.n_rows if has_data else 0, lang=lang if lang in TEXTS else "en",
        seed=result.get("seed"), labels=run.get("labels"))
    return bundle(spec, core)
