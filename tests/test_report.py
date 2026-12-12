"""Черновик отчёта (этап 6): web/src/report.ts настоящим Node 22.6+.

Разделы «Методы» и «Результаты» по Welham, стр. 539–542: что и как
сделано, P до трёх знаков (стр. 542), отклонения от плана — открыто.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "web" / "src"

ENTRY = {
    "seq": 1, "at": "2026-12-12T10:00:00Z", "method": "mean_comparisons",
    "label": "Сравнение средних", "columns": {"response": "урожай", "group": "азот"},
    "params": {"procedure": "dunnett", "control": "N0", "alpha": 0.05},
    "stat": None, "question": "q1", "n": 24, "p": 0.0123, "alpha": 0.05,
    "significant": True, "aic": None, "warnings": [], "selected": None,
    "pairs": ["N2 − N0"], "afterResult": False, "reason": "",
    "data": {"file": "milho.csv", "sha256": "ab", "rows": 24}, "plan": [],
}


def _report(extra: str = "") -> str:
    exe = shutil.which("node")
    if exe is None:
        pytest.skip("нужен Node 22.6+ для запуска web/src/report.ts")
    rep, plan = (json.dumps((SRC / n).as_uri()) for n in ("report.ts", "plan.ts"))
    script = (
        f"Promise.all([import({rep}), import({plan})]).then(([r, p]) => {{"
        f" const t = (k) => k; const entry = {json.dumps(ENTRY, ensure_ascii=False)};"
        " const input = {entries: [entry], plan: {...p.EMPTY_PLAN, alpha: 0.05,"
        " comparisons: 'control', control: 'N0'}, context: '', appVersion: '1.0',"
        " date: '2026-12-12T10:00:00Z', labels: {mean_comparisons: {slots: {response: 'Значения',"
        " group: 'Фактор'}, params: {procedure: 'Процедура', control: 'Контроль'}}}};"
        f" {extra} return r.buildReport(input, t); }})"
        ".then((v) => process.stdout.write(v))")
    out = subprocess.run([exe, "--experimental-strip-types", "--no-warnings", "-e", script],
                         capture_output=True, text=True, encoding="utf-8", check=True)
    return out.stdout


def test_methods_use_form_labels_not_raw_keys() -> None:
    text = _report()
    assert "Значения: урожай" in text and "Фактор: азот" in text
    assert "Процедура: dunnett" in text  # нет перевода варианта — само значение
    assert "response:" not in text and "procedure =" not in text


def test_results_list_significant_pairs_and_p_to_three_places() -> None:
    text = _report()
    assert "N2 − N0" in text
    assert "0.012" in text and "0.0123" not in text


def test_plan_line_is_short_and_names_the_control() -> None:
    text = _report()
    assert "- report.comparisons: plan.cmp.control; report.control" in text


def test_no_significant_pairs_is_said_explicitly() -> None:
    text = _report("entry.pairs = [];")
    assert "report.pairs: report.noPairs" in text


def test_without_labels_raw_keys_remain() -> None:
    text = _report("delete input.labels;")
    assert "response: урожай" in text
