"""Шаг 5 (P5): страница «Методы и проверка» собирается из каталога, карты и тестов.

Совпадение закоммиченных страниц и methods.json с генератором проверяет
test_static_pages.py::test_committed_pages_match_the_generator (methods_page входит в pages()).
"""

from __future__ import annotations

import html as html_lib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
sys.path.insert(0, str(ROOT / "tools"))
import method_pages  # noqa: E402
import methods_page  # noqa: E402
import static_pages  # noqa: E402
from core.validation.catalog import CATALOG  # noqa: E402

DATA = json.loads(methods_page.JSON_OUT.read_text(encoding="utf-8"))
IDS = [m.method for m in CATALOG]


def _html(lang: str) -> str:
    path = static_pages.PUBLIC / static_pages.page_path("methods", lang).strip("/") / "index.html"
    return path.read_text(encoding="utf-8")


def _esc(text: str) -> str:
    return html_lib.escape(text)


def _method(method: str) -> dict:
    return next(m for m in DATA["methods"] if m["id"] == method)


@pytest.mark.parametrize("lang", static_pages.LANGS)
def test_every_catalog_method_is_on_the_page(lang: str) -> None:
    html = _html(lang)
    listed = re.findall(r'<li id="([a-z0-9_]+)">', html)
    assert sorted(listed) == sorted(IDS) and len(listed) == len(set(listed))
    groups = re.findall(r'<h2 id="(group-[a-z-]+)">', html)  # по одному заголовку на группу
    assert len(groups) == len(set(groups)) == len(methods_page.GROUP_IDS)
    assert DATA["methods_count"] == len(IDS) == len(DATA["methods"])
    assert [m["id"] for m in DATA["methods"]] == IDS


def test_every_method_has_a_source_in_the_map_tree() -> None:
    assert [m for m in IDS if not methods_page.tree_sources()[m]] == []


def test_audit_reference_covers_catalog_methods_only() -> None:
    reference = json.loads(methods_page.REFERENCE.read_text(encoding="utf-8"))
    assert set(reference["methods"]) <= set(IDS) and len(reference["methods"]) == 41
    assert all(set(v) == {"ru", "en", "pt"} and all(v.values()) for v in reference["methods"].values())
    later = reference.get("later", {})  # сверки после аудита 2: свой источник и дата
    assert set(later) <= set(IDS) and not set(later) & set(reference["methods"])
    assert all(set(v) == {"source", "date", "ru", "en", "pt"} for v in later.values())
    unverified = [m["id"] for m in DATA["methods"] if not m["audit_reference"]]
    assert len(unverified) == len(IDS) - 41 - len(later)
    ru = _html("ru")
    if not unverified:  # у всех методов есть эталон — раздела нет
        assert "<h2>Не проверено" not in ru
        return
    block = ru[ru.index("<h2>Не проверено"):ru.index("<h2>Пометка")]
    # методы — ссылкой на страницу-объяснение
    assert re.findall(r'<a href="/ru/methods/([a-z0-9_]+)/">', block) == unverified


def test_proposed_mark_follows_the_tree() -> None:
    for m in DATA["methods"]:
        assert m["proposed"] == any("предл." in s for s in m["sources"]), m["id"]
    assert _method("rm_anova")["proposed"] and not _method("one_way_anova")["proposed"]


def test_every_biostat_mark_in_the_code_is_listed() -> None:
    """Новый порог [BioStat] в коде без строки на странице — тест падает (и наоборот)."""
    anchors = [a for rule in methods_page.BIOSTAT_RULES for a in rule["anchors"]]
    marked = methods_page.biostat_marked_lines()
    unlisted = [(f, line) for f, line in marked if not any(a in line for a in anchors)]
    stale = [a for a in anchors if not any(a in line for _f, line in marked)]
    assert unlisted == [] and stale == []
    assert all(set(r["text"]) == {"ru", "en", "pt"} for r in methods_page.BIOSTAT_RULES)


def test_book_refs_come_from_tests_that_call_the_method() -> None:
    assert "Table 4.5" in _method("one_way_anova")["book_refs"]["welham"]
    assert "Table 18.10" not in _method("one_way_anova")["book_refs"]["welham"]  # только карта
    assert "Table 8.4" in _method("factorial_anova")["book_refs"]["welham"]
    assert "Table 20.2" in _method("mann_whitney")["book_refs"]["witte"]
    assert "lme4" in _method("glmm_analysis")["external_reference_in_tests"]


def test_called_counts_function_and_bridge_calls_only() -> None:
    import ast

    tree = ast.parse('one_way_anova(a)\nrun("mann_whitney", t)\nx = {"wilcoxon": 1}\ntable("ancova")\n')
    assert methods_page._called(tree) == {"one_way_anova", "mann_whitney"}


def test_sources_are_translated_like_the_map() -> None:
    words = methods_page.source_words()
    assert methods_page.format_source("кн. стр. 74–84", "en", words) == "book p. 74–84"
    assert methods_page.format_source("кн. гл. 14", "pt", words) == "livro cap. 14"
    assert methods_page.format_source("кн. стр. 74–84", "ru", words) == "кн. стр. 74–84"


@pytest.mark.parametrize("lang", static_pages.LANGS)
def test_page_is_static_and_seo_complete(lang: str) -> None:
    html = _html(lang)
    assert re.findall(r"<script[^>]*>.*?</script>", html, re.S) == ['<script src="/back.js" defer></script>']
    assert not re.search(r"\son[a-z]+=", html)
    url = f"https://biostat.app{static_pages.page_path('methods', lang)}"
    assert f'<link rel="canonical" href="{url}" />' in html
    assert sorted(re.findall(r'hreflang="([a-z-]+)" href=', html)) == ["en", "pt", "ru", "x-default"]
    desc = re.search(r'<meta name="description" content="([^"]+)"', html).group(1)
    assert 50 <= len(desc) <= 160
    assert '<a href="/methods.json">' in html


def test_sitemap_and_footers_link_the_page() -> None:
    sitemap = (WEB / "public" / "sitemap.xml").read_text(encoding="utf-8")
    for lang in static_pages.LANGS:
        assert f"<loc>https://biostat.app{static_pages.page_path('methods', lang)}</loc>" in sitemap
    app = (WEB / "src" / "App.tsx").read_text(encoding="utf-8")
    assert '[pagePath("methods", lang), t("footer.methods")]' in app


def test_proposed_refs_belong_to_their_author():
    """[предл.: Автор …] — ссылки внутри относятся к Автору, а не к книге докстринга модуля.

    Agresti 2002, Table 10.1 попадала в «Welham — сверяют тесты» у mcnemar_test: слово «книга»
    в докстринге модуля совпадало с шаблоном Welham.
    """
    doc = "Эталоны — числа Witte там, где книга их даёт."
    refs = methods_page._book_refs("[предл.: Agresti 2002, Table 10.1] одобрение в двух опросах", doc)
    assert refs == {"welham": set(), "witte": set()}
    refs = methods_page._book_refs("Welham, стр. 455; [предл.: Witte стр. 392–396]", "")
    assert refs == {"welham": {"стр. 455"}, "witte": {"стр. 392–396"}}


def test_mcnemar_has_no_welham_refs():
    """В тестах mcnemar_test ссылок на Welham нет — только Agresti и Witte."""
    row = next(m for m in methods_page.methods_data()["methods"] if m["id"] == "mcnemar_test")
    assert row["book_refs"]["welham"] == []


def test_ref_belongs_to_the_book_named_before_it():
    """«Witte 7.3, стр. 132 … расхождение с Welham (стр. 301–305)»: 132 — Witte, 301–305 — Welham.

    Раньше весь контекст доставался одной книге, и у regression_details в «Witte — сверяют
    тесты» стояла Welham стр. 301–305.
    """
    ctx = "Witte 7.3, стр. 132: прогноз. Расхождение с Welham (стр. 301–305): SE; Witte, стр. 134."
    assert methods_page._book_refs(ctx, "") == {"witte": {"стр. 132", "стр. 134"}, "welham": {"стр. 301–305"}}
    row = next(m for m in methods_page.methods_data()["methods"] if m["id"] == "regression_details")
    assert "стр. 301–305" not in row["book_refs"]["witte"] and "стр. 301–305" in row["book_refs"]["welham"]


@pytest.mark.parametrize("lang", static_pages.LANGS)
def test_list_line_is_name_and_summary_without_check_facts(lang: str) -> None:
    """Строка списка — название и «зачем метод»; факты проверки — только на странице метода."""
    html, contents = _html(lang), method_pages.contents()
    for mid in IDS:
        line = re.search(rf'<li id="{mid}">(.*?)</li>', html).group(1)
        assert line.endswith(" — " + _esc(contents[mid][lang]["summary"])), (lang, mid)
    t = methods_page.TEXTS[lang]
    assert t["tests"] not in html.split('<ul class="mlist">', 1)[1]


def test_summaries_are_one_plain_line_in_every_language() -> None:
    """summary: со строчной буквы (кроме аббревиатур), без точки, без формул и подстановок."""
    for mid, c in method_pages.contents().items():
        for lang in ("ru", "en", "pt"):
            text = c[lang]["summary"]
            assert 30 <= len(text) <= 140 and not text.endswith("."), (mid, lang, len(text))
            assert text[0].islower() or text[:2].isupper(), (mid, lang)
            assert not re.search(r"[$⟦⟧`]|method:", text), (mid, lang)


@pytest.mark.parametrize("lang", static_pages.LANGS)
def test_source_line_names_the_book(lang: str) -> None:
    """«Источник: Welham et al. (2015), стр. 320» в блоке «Источники», без «кн.» и «book»."""
    line = methods_page.source_line(_method("inverse_prediction"), lang)
    assert "Welham et al. (2015)" in line and not re.search(r"\bкн\.|\bbook\b|\blivro\b", line)
    page = (static_pages.PUBLIC / static_pages.page_path("methods/inverse_prediction", lang).strip("/")
            / "index.html").read_text(encoding="utf-8")
    sources = page[page.index('id="sources"'):page.index('class="cta"')]
    assert _esc(line) in sources


def test_source_words_read_every_pair_of_the_map() -> None:
    """Последняя пара словаря («ДИ» → «CI») терялась: в en и pt «ДИ» оставалось по-русски."""
    ts = (methods_page.ROOT / "web" / "src" / "SensoryMap.tsx").read_text(encoding="utf-8")
    block = ts[ts.index("const SOURCE_WORDS"):ts.index("};", ts.index("const SOURCE_WORDS"))]
    words = methods_page.source_words()
    for lang, ci in (("en", "CI"), ("pt", "IC")):
        part = block[block.index(f"{lang}: ["):]
        part = part[:part.index("]],") + 3]
        assert len(words[lang]) == len(re.findall(r'\["[^"]+", "[^"]+"\]', part)) and ("ДИ", ci) in words[lang]
