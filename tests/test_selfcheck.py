"""Страница /selfcheck/: архива достаточно для сверки, исходы крайних таблиц записаны и не изменились."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools import edge_check

ROOT = Path(__file__).resolve().parents[1]
FILES = re.findall(r'^  "([^"]+)",$', (ROOT / "web" / "build-selfcheck.mjs").read_text(encoding="utf-8"), re.M)


@pytest.mark.parametrize("group", edge_check.groups())
def test_outcomes_on_edge_tables_have_not_changed(group: str) -> None:
    """Намеренная правка: python tools/edge_check.py --save."""
    count, found = edge_check.check(group)
    assert count and not found, "\n".join(found[:20])


def test_no_edge_run_is_recorded_as_a_crash() -> None:
    saved = json.loads(edge_check.OUTCOMES.read_text(encoding="utf-8"))
    assert not [(g, n) for g, runs in saved.items() for n, text in runs.items() if text.startswith("СБОЙ")]
    assert set(saved) == set(edge_check.groups())


def test_the_archive_has_everything_the_page_runs(tmp_path: Path) -> None:
    """В браузере рядом только ядро и архив: лишний импорт из репозитория там упадёт."""
    box, home = tmp_path / "selfcheck", tmp_path / "home"
    for name in [*FILES, "tests/golden/b_ties.json", "tests/golden/n_zero_group.json"]:
        (box / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, box / name)
    shutil.copytree(ROOT / "core", home / "core", ignore=shutil.ignore_patterns("__pycache__"))
    source = (ROOT / "web" / "src" / "selfcheck" / "selfcheck.ts").read_text(encoding="utf-8")
    golden = re.search(r"const GOLDEN = `\n(.*?)`;", source, re.S)[1]
    code = (f"import sys\nsys.path[:0] = [{str(box)!r}, {str(home)!r}]\nfrom tools import edge_check, r_check\n"
            f"edge_check._kinds = lambda: {{'count_regression': 'structured'}}\n__name = 'n_zero_group'\n{golden}\n"
            "count, found = sum(map(len, _case['numbers'])), _found\n"
            "print(json.dumps([count, found, edge_check.check('count_regression')[1], r_check.__file__]))")
    done = subprocess.run([sys.executable, "-X", "utf8", "-W", "ignore", "-c", code], cwd=home, capture_output=True, text=True,
                          encoding="utf-8")
    assert done.returncode == 0, done.stderr[-2000:]
    count, found, edges, file = json.loads(done.stdout.strip().splitlines()[-1])
    assert count > 800 and found == [] and edges == [] and Path(file).is_relative_to(box)


def test_the_page_is_not_indexed() -> None:
    page = (ROOT / "web" / "selfcheck" / "index.html").read_text(encoding="utf-8")
    assert '<meta name="robots" content="noindex" />' in page
    assert "selfcheck" not in (ROOT / "web" / "public" / "sitemap.xml").read_text(encoding="utf-8")
