"""Отказы ядра текстом (raise ValueError) переведены: до 23.12.2026 на en и pt их видели по-русски."""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "web" / "src" / "coreErrors.ts"
_INTERNAL = {"Колонки должны быть одной длины", "x и y должны быть одной длины", "Число меток не совпадает с числом групп",
             "alpha должен быть в (0, 1)", "ci_level должен быть в (0, 1)", "level должен быть в (0, 1)", "replicates ≥ 1",
             "Источник не содержит остатков. Передай результат simple_linear_regression.", "Цель автопилота: X",
             "Неизвестный вид вызова: X"}  # до пользователя не доходят: форма таких значений не шлёт


def _raised() -> set[str]:
    """Тексты raise ValueError ядра; подставленные значения — «X»."""
    out = set()
    for path in (ROOT / "core").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            call = node.exc if isinstance(node, ast.Raise) else None
            if not (isinstance(call, ast.Call) and getattr(call.func, "id", "") == "ValueError" and call.args):
                continue
            text = call.args[0]
            parts = text.values if isinstance(text, ast.JoinedStr) else [text]
            out.add("".join(p.value if isinstance(p, ast.Constant) else "X" for p in parts))
    return {t for t in out if "∈" not in t} - _INTERNAL


def _templates() -> list[tuple[str, str, str]]:
    rows = re.findall(r'^  \["(.*?)", "(.*?)", "(.*?)"\],$', SOURCE.read_text(encoding="utf-8"), re.M)
    assert len(rows) > 50
    return rows


def test_every_core_refusal_has_a_translation() -> None:
    patterns = [re.compile("(.*?)".join(map(re.escape, re.split(r"\{\d\}", ru))) + "$", re.S) for ru, _, _ in _templates()]
    missing = [t for t in _raised() if not any(p.match(t) for p in patterns)]
    assert missing == []


def test_translations_keep_the_inserted_values() -> None:
    for ru, en, pt in _templates():
        slots = set(re.findall(r"\{\d\}", ru))
        for text in (en, pt):
            assert not re.search("[а-яё]", text, re.I), text
            assert set(re.findall(r"\{\d\}", text)) <= slots and (set(re.findall(r"\{\d\}", text)) == slots or ru.startswith("{1} нужна")), text


@pytest.mark.parametrize(("message", "lang", "shown"), [
    ("Нужно ровно 2 группы, найдено 3: A, B, C", "en", "Exactly 2 groups are needed, found 3: A, B, C"),
    ("Нет колонки: yield", "pt", "Não existe a coluna: yield"),
    ("Нет колонки: yield", "ru", "Нет колонки: yield"),
    ("degree ∈ [1, 10]", "en", "A setting is out of range: degree ∈ [1, 10]"),
    ("something else", "en", "something else"),
])
def test_messages_are_shown_in_the_language_of_the_page(message: str, lang: str, shown: str) -> None:
    exe = shutil.which("node")
    version = subprocess.run([exe, "--version"], capture_output=True, text=True, encoding="utf-8").stdout if exe else ""
    if not exe or tuple(int(x) for x in version.strip().lstrip("v").split(".")[:2]) < (22, 6):
        pytest.skip("нужен Node 22.6+")
    script = (f"import({json.dumps(SOURCE.as_uri())}).then((m) => process.stdout.write("
              f"m.translateCoreError({json.dumps(message)}, {json.dumps(lang)})))")
    out = subprocess.run([exe, "--experimental-strip-types", "--no-warnings", "-e", script], capture_output=True, text=True,
                         encoding="utf-8", check=True)
    assert out.stdout == shown
