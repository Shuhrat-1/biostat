"""Весь журнал анализа одним ноутбуком (и тем же скриптом): данные один раз, прогоны по порядку.

Каждый прогон — снимок вызова на момент расчёта: модуль, вид вызова, роли, точные аргументы
(с seed), переопределения типов колонок, числа и подписи сайта. Выгрузка повторяет прогоны
тем же ядром и кладёт вывод в ячейки: ноутбук читается без запуска, а «Run All» даёт тот же
вывод и сверяет каждый прогон с сайтом.
"""

from __future__ import annotations

import contextlib
import io
import json
import zipfile
from typing import Any

from core.export import (CORE_NAME, FUNCS, LABEL_KINDS, PACKAGES, SETUP, _code, _md, dict_literal,
                         expected_numbers, file_text, parse_settings, requirements_text, runtime_versions,
                         sha256, text_literal)
from core.export_texts import TEXTS


def _merged_labels(runs: list[dict]) -> dict[str, dict[str, str]]:
    """Подписи всех прогонов в одном словаре LABELS."""
    out: dict[str, dict[str, str]] = {k: {} for k in LABEL_KINDS}
    for run in runs:
        for kind in LABEL_KINDS:
            out[kind] |= {k: v for k, v in ((run.get("labels") or {}).get(kind) or {}).items() if v and v != k}
    return out


def _tables(raw: bytes | None, runs: list[dict]) -> tuple[list[dict], list[Any]]:
    """Настройки чтения и таблица каждого прогона; одинаковые переопределения — одна таблица."""
    from core.validation.parser import parse_file

    cache: dict[str, tuple[dict, Any]] = {}
    settings, tables = [], []
    for run in runs:
        if raw is None or run["kind"] == "planning":
            settings.append({}), tables.append(None)
            continue
        key = json.dumps(run.get("overrides") or {}, sort_keys=True, ensure_ascii=False)
        if key not in cache:
            table = parse_file(raw, type_overrides=run.get("overrides") or {})
            cache[key] = (parse_settings(table), table)
        settings.append(cache[key][0]), tables.append(cache[key][1])
    return settings, tables


def _params(run: dict) -> dict:
    seed = (run.get("result") or {}).get("seed")
    return dict(run.get("params") or {}) | ({"seed": seed} if seed is not None else {})


def _call_code(k: int, run: dict, parse_name: str | None) -> str:
    table = "None" if parse_name is None else parse_name
    return (f"result = run_method({table}, {run['method']!r}, {dict_literal(run.get('columns') or {})},\n"
            f"                    {dict_literal(_params(run), 24)},\n"
            f"                    module={run['module']!r}, kind={run['kind']!r})\n"
            f"show(result)\nEXPECTED = {dict_literal(expected_numbers(run['result']))}\n"
            f"RESULTS[{k}] = (result, check(result, EXPECTED))")


def _run_markdown(k: int, run: dict, t: dict[str, str], types_changed: bool) -> str:
    res = run["result"]
    site = ", ".join(x for x in (run.get("stat"), f"P = {res['p_value']:.3g}" if res.get("p_value") is not None
                                 else None, f"n = {res['n']}" if res.get("n") is not None else None) if x)
    lines = [f"## {t['j_run']} {k} — {run.get('label') or run['method']}, {run.get('time', '')}".rstrip(", "),
             f"{t['j_on_site']}: {site}." if site else ""]
    lines += [f"> {note}" for note in run.get("notes") or []]
    if types_changed:
        lines.append(f"> {t['j_types_note']}")
    return "\n\n".join(x for x in lines if x)


SUMMARY = '''summary = pd.DataFrame([{{"{run}": k, "{method}": res.method, "P": res.p_value, "n": res.n, "{ok}": ok}}
                        for k, (res, ok) in RESULTS.items()], dtype=object)
print(summary.to_string(index=False))
print("\\n{all_ok}" if summary["{ok}"].all() else "\\n{not_all}")'''


class _Kernel:
    """Ячейки кода выполняются здесь же, в одном пространстве имён — вывод для ноутбука."""

    def __init__(self) -> None:
        self.ns: dict[str, Any] = {"__name__": "__biostat_journal__"}
        self.count = 0

    def run(self, code: str) -> dict:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, f"<cell {self.count + 1}>", "exec"), self.ns)  # noqa: S102 — свой код
        self.count += 1
        cell = _code(code)
        cell["execution_count"] = self.count
        text = buf.getvalue()
        if text:
            cell["outputs"] = [{"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)}]
        return cell


def _cells(raw: bytes | None, runs: list[dict], meta: dict, lang: str, kernel: _Kernel | None) -> list[dict]:
    """Ячейки: заголовок, подготовка, данные, функции, прогоны, сводка."""
    t = TEXTS[lang]
    code = kernel.run if kernel else _code
    settings, tables = _tables(raw, runs)
    first = next((s for s in settings if s), None)
    encoding = next((tb.dialect.encoding for tb in tables if tb is not None), "utf-8")
    data = file_text(raw, encoding) if raw is not None else None
    cells = [_md(_title(raw, runs, meta, t)),
             code(SETUP.format(here="Path.cwd()", core=CORE_NAME, core_comment=t["core_comment"],
                               pyarrow_comment=t["pyarrow_comment"], stdout_comment=t["stdout_comment"]))]
    if data is not None:
        cells += [_md(f"## {t['nb_data']}\n{t['j_data_note']}"),
                  code(f"# {t['data_comment']} (SHA-256 {sha256(raw)[:16]}…)\nDATA = {text_literal(data)}\n\n"
                       f"# {t['parse_comment']}\nPARSE = {dict_literal(first or {})}\n\n"
                       'table = parse_file(DATA.encode("utf-8"), **PARSE)')]
    cells.append(code(f"# {t['labels_comment']}\nLABELS = {dict_literal(_merged_labels(runs))}\n\n\n"
                      + FUNCS.format(**t) + "\n\n\nRESULTS = {}"))
    for k, (run, parse) in enumerate(zip(runs, settings), start=1):
        changed = bool(parse) and parse != first
        name = None if not parse else ("table" if not changed else f"table_{k}")
        cells.append(_md(_run_markdown(k, run, t, changed)))
        pre = f"PARSE_{k} = {dict_literal(parse)}\n{name} = parse_file(DATA.encode(\"utf-8\"), **PARSE_{k})\n\n" \
            if changed else ""
        cells.append(code(pre + _call_code(k, run, name)))
    cells += [_md(f"## {t['j_summary']}"),
              code(SUMMARY.format(run=t["j_col_run"], method=t["j_col_method"], ok=t["j_col_ok"],
                                  all_ok=t["j_all_ok"], not_all=t["j_not_all"]))]
    return cells


def _title(raw: bytes | None, runs: list[dict], meta: dict, t: dict[str, str]) -> str:
    v = meta.get("versions") or runtime_versions()
    env = ", ".join(f"{k} {v[k]}" for k in PACKAGES if k in v and k != "charset-normalizer")
    rows = [f"{t['data']}: " + (f"{meta.get('file') or 'data.csv'} — {meta.get('rows', '?')} {t['lines']}, "
                                f"SHA-256 {sha256(raw)[:16]}…" if raw is not None else t["no_data"]),
            f"{t['j_runs']}: {len(runs)}" + (f" ({runs[0].get('time', '')}–{runs[-1].get('time', '')})" if runs else ""),
            f"{t['core']}: {CORE_NAME}" + (f", SHA-256 {meta['core_sha256'][:16]}…" if meta.get("core_sha256") else ""),
            f"{t['env']}: " + (f"Pyodide {v['pyodide']} — " if "pyodide" in v else "") + f"Python {v.get('python', '?')}; {env}"]
    rows += [f"{line}" for line in meta.get("plan") or []]
    return f"# BioStat — {t['j_title']}\n\n```\n" + "\n".join(rows) + f"\n```\n\n{t['j_nb_setup']}"


def notebook(raw: bytes | None, runs: list[dict], meta: dict, lang: str, execute: bool = True) -> str:
    """journal.ipynb; execute — ячейки с выводом (прогоны повторяются здесь же)."""
    cells = _cells(raw, runs, meta, lang, _Kernel() if execute else None)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(nb, ensure_ascii=False, indent=1) + "\n"


def script(raw: bytes | None, runs: list[dict], meta: dict, lang: str) -> str:
    """journal.py: те же ячейки подряд; текстовые ячейки — комментариями; код выхода — все ли совпали."""
    t = TEXTS[lang]
    parts = [f'r"""{_title(raw, runs, meta, t)[2:]}\n\n{t["run_help"]}\n{t["j_run_help"]}\n"""']
    for cell in _cells(raw, runs, meta, lang, None)[1:]:
        src = "".join(cell["source"])
        parts.append(src if cell["cell_type"] == "code" else "\n".join(f"# {x}" if x else "#" for x in src.splitlines()))
    parts[1] = parts[1].replace("Path.cwd()", "Path(__file__).resolve().parent")
    return "\n\n".join(parts) + "\n\nsys.exit(0 if all(ok for _, ok in RESULTS.values()) else 1)\n"


def build_journal(raw: bytes | None, runs: list[dict], meta: dict, core: bytes, lang: str = "ru") -> bytes:
    """ZIP: journal.ipynb (с выводом), journal.py, ядро, requirements.txt."""
    lang = lang if lang in TEXTS else "en"
    meta = dict(meta) | {"core_sha256": sha256(core), "versions": runtime_versions()}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("journal.ipynb", notebook(raw, runs, meta, lang))
        z.writestr("journal.py", script(raw, runs, meta, lang))
        z.writestr(CORE_NAME, core)
        z.writestr("requirements.txt", requirements_text(meta["versions"], lang))
    return buf.getvalue()
