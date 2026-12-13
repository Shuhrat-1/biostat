"""Разбор числового поля: «0.» и «0.0» не теряют точку, запятая — разделитель."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "web" / "src" / "numberText.ts"


def _eval(expr: str):
    exe = shutil.which("node")
    if exe is None:
        pytest.skip("нужен Node 22.6+")
    script = (f"import({json.dumps(SRC.as_uri())}).then((m) => "
              f"process.stdout.write(JSON.stringify({expr})))")
    out = subprocess.run([exe, "--experimental-strip-types", "--no-warnings", "-e", script],
                         capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


def test_typing_zero_point_zero_one() -> None:
    steps = ["0", "0.", "0.0", "0.01"]
    got = _eval(f"{json.dumps(steps)}.map((s) => m.parseNumberText(s))")
    assert got == [0, 0, 0, 0.01]
    # Набор «0.0» не перезаписывается внешним значением 0 — точка остаётся в поле.
    assert _eval('[m.needsSync("0.", 0), m.needsSync("0.0", 0), m.needsSync("0.01", 0.01)]') == \
        [False, False, False]


def test_comma_and_unfinished_input() -> None:
    got = _eval('["0,05", ".5", "-", "", "abc", "1e-3", "1,2,3"].map((s) => m.parseNumberText(s))')
    assert got == [0.05, 0.5, None, None, None, 0.001, None]


def test_external_change_resyncs() -> None:
    assert _eval('[m.needsSync("0.05", 0.01), m.needsSync("", 0.05), m.needsSync("", null)]') == \
        [True, True, False]
