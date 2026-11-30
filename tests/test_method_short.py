"""Короткие страницы методов без полного объяснения (tools/method_short.py).

Совпадение файлов в web/public с генератором — в test_method_pages.py
(test_committed_page_matches_generator_and_has_no_inline_script).
"""

from __future__ import annotations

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
SITEMAP = (ROOT / "web" / "public" / "sitemap.xml").read_text(encoding="utf-8")
CYRILLIC = re.compile(r"[А-Яа-яЁё]")


def _html(mid: str, lang: str) -> str:
    return PAGES[mp.page_file(f"methods/{mid}", lang)]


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


@pytest.mark.parametrize("mid,lang", SHORT)
def test_short_page_structure(mid: str, lang: str) -> None:
    page, ch = _html(mid, lang), mp.CHROME[lang]
    assert ms.TEXTS[lang]["soon"] in page
    assert '<section id="what">' in page and '<section id="map">' in page
    assert page.count('<div class="path"') == len(ms._leaves(mid)) >= 1
    assert page.count(f'<a class="cta" href="/?method={mid}&amp;lang={lang}">{ch["cta"]}</a>') == 1
    assert page.index('id="sources"') < page.index('class="cta"')
    assert f'href="{static_pages.page_path("methods", lang)}#{mid}"' in page  # назад к карточке
    for target in re.findall(r'class="mlink" href="(?:/[a-z]{2})?/methods/([a-z0-9_]+)/"', page):
        assert mp.page_file(f"methods/{target}", lang) in PAGES, (mid, target)  # соседи — на страницы


@pytest.mark.parametrize("mid,lang", [x for x in SHORT if x[1] != "ru"])
def test_short_page_has_no_russian_text(mid: str, lang: str) -> None:
    found = CYRILLIC.findall(_text(_html(mid, lang)).replace("Русский", ""))
    assert not found, (mid, lang, "".join(found)[:40])


def test_method_without_slots_says_what_it_reads() -> None:
    """Без слотов колонок: describe_all берёт все числовые колонки файла, остальные — значения формы.

    describe_all говорил «Данные не нужны», хотя без файла считать нечего.
    """
    specs = {m.method: m for m in CATALOG if not m.slot_labels}
    for mid in ms.WHOLE_FILE:  # полные страницы на всех языках (A-tr) — раздел проверяется сам
        assert mid in specs
        for lang in mp.LANGS:
            section = ms.what_section(mid, lang)
            assert ms.TEXTS[lang]["all_numeric"] in section and ms.TEXTS[lang]["no_data"] not in section
    pages = [(mid, lang) for mid, lang in SHORT if mid in specs]
    for mid, lang in pages:
        page, texts = _html(mid, lang), ms.TEXTS[lang]
        if mid in ms.WHOLE_FILE:
            assert texts["all_numeric"] in page and texts["no_data"] not in page
        else:
            assert specs[mid].params, mid  # «значения в форме» — у метода должны быть параметры
            assert texts["no_data"] in page


def test_siblings_exclude_the_method_itself() -> None:
    """Соседи на развилке — без самого метода, на всех коротких страницах.

    Раньше тест брал ru-страницу mann_whitney; у неё теперь полный текст (M4, A1).
    """
    checked = 0
    for mid, lang in SHORT:
        heading = re.escape(ms.TEXTS[lang]["siblings"])
        near = re.search(rf"{heading}</h3>\n    <ul>(.*?)</ul>", _html(mid, lang), re.S)
        if near:
            checked += 1
            own = f'href="{static_pages.page_path(f"methods/{mid}", lang)}"'
            assert own not in near.group(1), (mid, lang)
    assert checked or not SHORT


@pytest.mark.parametrize("mid,lang", SHORT)
def test_short_page_in_sitemap_with_all_languages(mid: str, lang: str) -> None:
    loc = "https://biostat.app" + static_pages.page_path(f"methods/{mid}", lang)
    entry = re.search(rf"<loc>{re.escape(loc)}</loc>(.*?)</url>", SITEMAP, re.S)
    assert entry, (mid, lang)
    assert [x for x, _ in re.findall(r'hreflang="([a-z-]+)" href="([^"]+)"', entry.group(1))] == \
        ["en", "ru", "pt", "x-default"]
