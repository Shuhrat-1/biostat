"""Короткие страницы методов без полного объяснения (tools/method_short.py).

После M4 у всех методов каталога полные страницы на трёх языках, и коротких
страниц на сайте нет. Генератор остаётся запасным путём: новый метод каталога
(или полный текст пока на одном языке) получает короткую страницу, а не 404.
Поэтому страницы проверяются на образце методов, собранных генератором напрямую.

Совпадение файлов в web/public с генератором — в test_method_pages.py
(test_committed_page_matches_generator_and_has_no_inline_script).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import method_pages as mp  # noqa: E402
import method_short as ms  # noqa: E402
import static_pages  # noqa: E402
from core.validation.catalog import CATALOG  # noqa: E402

PAGES = static_pages.pages()
SHORT = ms.short_pages()
DATA = json.loads((ROOT / "web" / "public" / "methods.json").read_text(encoding="utf-8"))
# образец: несколько листьев (GLM), соседи на развилке (Манн–Уитни), без слотов —
# весь файл (describe_all) и только значения формы (sampling_scheme_power)
SAMPLE = [(mid, lang) for mid in ("glm_analysis", "mann_whitney", "describe_all", "sampling_scheme_power")
          for lang in mp.LANGS]
CYRILLIC = re.compile(r"[А-Яа-яЁё]")


def _html(mid: str, lang: str) -> str:
    return PAGES[mp.page_file(f"methods/{mid}", lang)]


def _short(mid: str, lang: str) -> str:
    return ms.short_page(mid, DATA, lang)


def _text(page: str) -> str:
    return re.sub(r"<[^>]+>", " ", page.split("<body", 1)[1])


def test_every_catalog_method_has_a_page_in_every_language() -> None:
    full = mp.contents()
    for m in CATALOG:
        for lang in mp.LANGS:
            assert mp.page_file(f"methods/{m.method}", lang) in PAGES, (m.method, lang)
            assert ((m.method, lang) in SHORT) == (lang not in full.get(m.method, {})), (m.method, lang)


def test_ru_only_full_text_gets_short_en_and_pt_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Волна переводов: полная страница пока только на ru — en и pt не должны вести в 404."""
    full = dict(mp.contents())
    full["paired_t"] = {"ru": {}}
    monkeypatch.setattr(mp, "contents", lambda: full)
    pairs = ms.short_pages()
    assert ("paired_t", "ru") not in pairs and {("paired_t", "en"), ("paired_t", "pt")} <= set(pairs)


@pytest.mark.parametrize("mid,lang", SAMPLE)
def test_short_page_structure(mid: str, lang: str) -> None:
    page, ch = _short(mid, lang), mp.CHROME[lang]
    assert ms.TEXTS[lang]["soon"] in page
    assert '<section id="what">' in page and '<section id="map">' in page
    assert page.count('<div class="path"') == len(ms._leaves(mid)) >= 1
    assert page.count(f'<a class="cta" href="/?method={mid}&amp;lang={lang}">{ch["cta"]}</a>') == 1
    assert page.index('id="sources"') < page.index('class="cta"')
    assert f'href="{static_pages.page_path("methods", lang)}#{mid}"' in page  # назад к карточке
    for target in re.findall(r'class="mlink" href="(?:/[a-z]{2})?/methods/([a-z0-9_]+)/"', page):
        assert mp.page_file(f"methods/{target}", lang) in PAGES, (mid, target)  # соседи — на страницы


@pytest.mark.parametrize("mid,lang", [x for x in SAMPLE if x[1] != "ru"])
def test_short_page_has_no_russian_text(mid: str, lang: str) -> None:
    found = CYRILLIC.findall(_text(_short(mid, lang)).replace("Русский", ""))
    assert not found, (mid, lang, "".join(found)[:40])


def test_every_method_builds_a_short_page_in_every_language() -> None:
    """Запасной путь работает для любого метода каталога, не только для образца."""
    for m in CATALOG:
        for lang in mp.LANGS:
            assert ms.TEXTS[lang]["soon"] in _short(m.method, lang), (m.method, lang)


def test_method_without_slots_says_what_it_reads() -> None:
    """Без слотов колонок: describe_all берёт все числовые колонки файла, остальные — значения формы."""
    specs = {m.method: m for m in CATALOG if not m.slot_labels}
    assert set(ms.WHOLE_FILE) <= set(specs)
    for mid in specs:
        for lang in mp.LANGS:
            page, texts = _short(mid, lang), ms.TEXTS[lang]
            if mid in ms.WHOLE_FILE:
                assert texts["all_numeric"] in page and texts["no_data"] not in page
            else:
                assert specs[mid].params, mid  # «значения в форме» — у метода должны быть параметры
                assert texts["no_data"] in page


@pytest.mark.parametrize("lang", mp.LANGS)
def test_siblings_exclude_the_method_itself(lang: str) -> None:
    heading = re.escape(ms.TEXTS[lang]["siblings"])
    near = re.search(rf"{heading}</h3>\n    <ul>(.*?)</ul>", _short("mann_whitney", lang), re.S).group(1)
    assert f'href="{static_pages.page_path("methods/mann_whitney", lang)}"' not in near
    assert f'href="{static_pages.page_path("methods/two_sample_t", lang)}"' in near
