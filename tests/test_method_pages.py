"""Шаг M1: страницы-объяснения методов (/ru/methods/<id>/) и словарь обозначений.

Совпадение файлов в web/public и content/math_tex.json с генератором проверяет и
test_static_pages.py::test_committed_pages_match_the_generator; здесь — содержание.
Ширина 375 px — tools/check_method_pages.mjs (Playwright, запуск в README).
"""

from __future__ import annotations

import html as html_lib
import inspect
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
sys.path.insert(0, str(ROOT / "tools"))
import method_pages as mp  # noqa: E402
import method_widgets  # noqa: E402
import methods_page  # noqa: E402
import static_pages  # noqa: E402
from core.validation.catalog import CATALOG  # noqa: E402
from rounding import fixed  # noqa: E402
from tests.book_ch14_data import EXAMINE_COLUMNS  # noqa: E402

CONTENTS = mp.contents()
WRITTEN = [(mid, lang) for mid, c in sorted(CONTENTS.items()) for lang in mp.LANGS if lang in c]
TRANSLATED = [(mid, lang) for mid, lang in WRITTEN if lang != "ru"]


def _pages_and_numbers() -> tuple[dict, set[tuple[float, str]]]:
    """Страницы и все числа, которые при их сборке округлялись."""
    seen: set[tuple[float, str]] = set()

    def spy(value: float, spec: str) -> str:
        seen.add((float(value), spec))
        return fixed(value, spec)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mp, "fixed", spy)
        patch.setattr(method_widgets, "fixed", spy)
        return static_pages.pages(), seen


PAGES, ROUNDED = _pages_and_numbers()
METHOD_IDS = {m.method for m in CATALOG}
WIDGET_JS = WEB / "public" / "methods" / "assets" / "groups-split.js"


def _html(mid: str, lang: str = "ru") -> str:
    return PAGES[mp.page_file(f"methods/{mid}", lang)]


def _text_only(page: str) -> str:
    """Видимый текст: без MathML-аннотаций TeX и тегов."""
    page = re.sub(r"<annotation[^>]*>.*?</annotation>", "", page, flags=re.S)
    return html_lib.unescape(re.sub(r"<[^>]+>", " ", page))


def test_full_page_for_written_languages_short_page_otherwise() -> None:
    assert {"one_way_anova", "two_sample_t", "welch_anova", "anova_permutation_test"} <= set(CONTENTS)
    for mid, c in CONTENTS.items():
        for lang in mp.LANGS:
            short = '<section id="what">' in _html(mid, lang)  # раздел есть только у короткой
            assert short == (lang not in c), (mid, lang)
    for lang in mp.LANGS:
        assert (mp.page_file("methods/symbols", lang) in PAGES) == bool(mp.available(lang)), lang


@pytest.mark.parametrize("path", [p for p in PAGES if "methods/" in p.as_posix() and p.suffix == ".html"])
def test_committed_page_matches_generator_and_has_no_inline_script(path: Path) -> None:
    page = PAGES[path]
    assert path.read_text(encoding="utf-8") == page
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", page)  # только внешние скрипты
    assert not re.search(r"\son\w+=", page)
    assert set(re.findall(r'<script src="([^"]+)"', page)) <= {"/back.js", "/methods/assets/groups-split.js"}


def test_numbers_on_the_pages_do_not_depend_on_the_computer() -> None:
    """0.11425 на Windows печаталось как 0.1142, на Linux как 0.1143: разница в 16-й цифре."""
    assert len(ROUNDED) > 1000
    unstable = [(v, spec) for v, spec in ROUNDED
                if {fixed(v * (1 + noise), spec) for noise in (-2e-14, 2e-14)} != {fixed(v, spec)}]
    assert unstable == []


@pytest.mark.parametrize(("value", "spec", "text"), [
    (0.11424999999999996, "+.4f", "+0.1143"), (0.11425000000000007, "+.4f", "+0.1143"),
    (62.5, ".0f", "63"), (-0.625, ".2f", "-0.63"), (0, ".2f", "0.00"), (17153136.4, ",.0f", "17,153,136"),
    (0.00025, ".1e", "2.5e-04"), (float("nan"), ".2f", "nan"), (float("inf"), ".1f", "inf")])
def test_half_of_the_last_digit_is_rounded_away_from_zero(value: float, spec: str, text: str) -> None:
    assert fixed(value, spec) == text


def test_every_tex_is_in_the_math_cache() -> None:
    needed = json.loads(PAGES[mp.MATH_TEX])
    cache = json.loads(mp.MATH_CACHE.read_text(encoding="utf-8"))
    missing = [t for kind in ("inline", "display") for t in needed[kind] if t not in cache[kind]]
    assert missing == [], "запустите node web/build-math.mjs, затем python tools/static_pages.py"
    assert all("tex-missing" not in p for p in PAGES.values() if isinstance(p, str))


@pytest.mark.parametrize("mid", sorted(CONTENTS))
def test_leaf_neighbours_and_signals_follow_the_map(mid: str) -> None:
    c, nodes, strengths = CONTENTS[mid], mp.tree_nodes(), mp.signal_strengths()
    assert nodes[c["leaf"]]["method"] == mid
    path = set(mp.leaf_path(c["leaf"]))
    for lang in (code for code in mp.LANGS if code in c):
        t = c[lang]
        for n in t["neighbours"]:
            assert n["method"] in METHOD_IDS
            assert all(s in strengths for s in n["signals"])
            if n["signals"]:
                assert all(n["method"] in _suggested_methods(s.split("#")[0]) for s in n["signals"]), n
            else:  # сосед выбирается веткой структуры: его лист — рядом с путём
                assert _near_path(n["method"], path, nodes), n
        assert all(s in strengths for k in t["checks"] for s in k["signals"])
        linked = [m for text in _strings(t) for m in mp.method_links(text)]
        assert set(linked) <= METHOD_IDS


def _suggested_methods(signal: str, literals: bool = True) -> set[str]:
    """Методы, к которым ведёт сигнал.

    suggests — метод или узел; узел (и слот targets) раскрывается до листьев
    поддерева: pre-узел трансформации ведёт к своему листу. Метод, который правило
    подставляет в params.method (Манн–Уитни при двух группах), — строковый литерал
    в исходнике правила.
    """
    import core.validation.recognizers  # noqa: F401
    from core.validation.recognize import REGISTRY

    nodes, targets = mp.tree_nodes(), json.loads(mp.TREE.read_text(encoding="utf-8"))["targets"]
    rule = next(r for r in REGISTRY if r.id == signal)
    slots = [targets.get(rule.suggests, [rule.suggests])]  # цель правила и цели его вариантов
    slots += [v for k, v in targets.items() if k.startswith(rule.suggests + "#")]
    found = {rule.suggests} | {m for ids in slots for nid in ids for m in _leaf_methods(nid, nodes)}
    if literals and rule.fn is not None:
        source = inspect.getsource(inspect.unwrap(rule.fn))
        found |= {m for m in METHOD_IDS if f'"{m}"' in source}
    return found


def _leaf_methods(nid: str, nodes: dict) -> set[str]:
    """Методы листьев поддерева узла nid (сам лист — его метод)."""
    if nid not in nodes:
        return set()
    if nodes[nid].get("method"):
        return {nodes[nid]["method"]}
    children = [k for k, n in nodes.items() if n.get("parent") == nid]
    return {m for k in children for m in _leaf_methods(k, nodes)}


def _near_path(method: str, path: set[str], nodes: dict) -> bool:
    leaves = [n for n in nodes.values() if n.get("method") == method]
    return any(n["parent"] in path or nodes[n["parent"]].get("parent") in path for n in leaves)


def _strings(obj) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in _strings(v)]
    return []


def test_symbols_are_defined_in_three_languages() -> None:
    symbols = json.loads(mp.SYMBOLS.read_text(encoding="utf-8"))
    assert all(set(v) == {"tex", "ru", "en", "pt"} and all(v.values()) for v in symbols.values())
    for c in CONTENTS.values():
        for lang in (code for code in mp.LANGS if code in c):
            assert set(c[lang].get("symbols", [])) <= set(symbols)


@pytest.mark.parametrize("mid,lang", WRITTEN)
def test_substitutions_resolved_and_markup_consumed(mid: str, lang: str) -> None:
    text = _text_only(_html(mid, lang))
    for leftover in ("⟦", "⟧", "$", "**", "](method:"):
        assert leftover not in text, leftover


def test_example_numbers_come_from_the_core() -> None:
    page = _html("one_way_anova")
    tex = json.loads(PAGES[mp.MATH_TEX])["display"]
    assert r"\frac{5.53/2}{0.85/15} = \frac{2.765}{0.0567} = 48.8,\qquad P = 2.7\cdot10^{-7}" in " ".join(tex)
    assert r"\eta^2 = \frac{SS_B}{SS_T} = 0.87" in " ".join(tex) and "= 0.84" in " ".join(tex)
    row = "<tr><td>Между сортами</td><td>2</td><td>5.53</td><td>2.765</td><td>48.8</td><td>&lt; 0.001</td></tr>"
    assert row in page and "<td>Внутри сортов</td><td>15</td><td>0.85</td><td>0.0567</td>" in page
    assert "SE каждой средней 0.097, SED 0.137, LSD (5 %) 0.293; η² = 0.87, ω² = 0.84" in page
    assert "пшеница 5.30, ячмень 4.75, овёс 3.95" in page


def test_example_copy_matches_example_data_ts() -> None:
    src = (WEB / "src" / "exampleData.ts").read_text(encoding="utf-8")
    block = src[src.index("const ROWS"):src.index("];", src.index("const ROWS"))]
    rows = [list(r) for r in re.findall(r'\["([^"]+)", "([^"]+)", "([^"]+)", "([^"]+)"\]', block)]
    header = re.search(r'ru: \{ header: "([^"]+)"', src).group(1).split(";")
    example = json.loads((mp.CONTENT / "examples" / "field_trial.json").read_text(encoding="utf-8"))
    assert example["rows"] == rows and example["columns"] == header


def test_path_uses_tree_labels() -> None:
    labels = json.loads(mp.TREE_LABELS.read_text(encoding="utf-8"))["ru"]["nodes"]
    expected = [labels[n].split(":")[0].strip() for n in mp.leaf_path("B4b.anova")[1:]]
    page = _html("one_way_anova")
    path = re.search(r'<div class="path"[^>]*>(.*?)</div>', page).group(1)
    assert re.findall(r"<span[^>]*>([^<]+)</span>", path) == expected
    assert "Независимые единицы" in expected


def test_hint_marker_comes_from_registry() -> None:
    page, strengths = _html("one_way_anova"), mp.signal_strengths()
    assert strengths["B4.8"] == "hint" and strengths["B4.5"] == "strong"
    assert '<span class="sig">B4.8</span> (подсказка)' in page
    assert '<span class="sig">B4.4</span> (подсказка)' in page
    assert '<span class="sig">B4.5</span> (подсказка)' not in page


def test_neighbour_names_are_quiet_links_to_pages() -> None:
    page = _html("one_way_anova")
    welch = '<a class="mlink" href="/ru/methods/welch_anova/" title="Открыть описание метода">'
    assert welch + "ANOVA Уэлча (неравные дисперсии)</a>" in page  # имя — из CATALOG; есть страница
    assert '<a class="mlink" href="/ru/methods/equivalence_test/"' in page  # ссылка в тексте; есть страница
    assert '<a class="mlink" href="/ru/methods/polynomial_contrasts/"' in page  # короткая страница
    css = (WEB / "public" / "methods" / "assets" / "method.css").read_text(encoding="utf-8")
    assert ".mp a.mlink { color: inherit; text-decoration: none; }" in css
    assert ".mp a.mlink:focus-visible { outline:" in css


def test_navigation_back_to_the_list() -> None:
    page = _html("one_way_anova")
    assert '<a class="toc-back" href="/ru/methods/#one_way_anova">↑ К списку методов</a>' in page
    assert '<a class="to-list" href="/ru/methods/#one_way_anova" aria-label="К списку методов">↑</a>' in page
    assert 'href="/ru/methods/#group-several-groups">Сравнение нескольких групп</a>' in page
    pager = re.search(r'<div class="pager">(.*?)</div>', page, re.S).group(1)
    linked = re.findall(r'href="/ru/methods/([a-z0-9_]+)/"', pager)
    assert linked and set(linked) <= {m for m, c in CONTENTS.items() if "ru" in c}  # только к страницам


def test_list_page_links_every_method_and_groups() -> None:
    lists = {x: PAGES[static_pages.PUBLIC / static_pages.page_path("methods", x).strip("/") / "index.html"]
             for x in mp.LANGS}
    for lang, page in lists.items():  # у каждого метода страница: полная или короткая
        heads = dict(re.findall(r'<li id="([a-z0-9_]+)">(.*?)</li>', page))
        assert sorted(heads) == sorted(m.method for m in CATALOG), lang  # все методы, якоря
        for mid, head in heads.items():
            assert head.startswith(f'<a href="{static_pages.page_path("methods/" + mid, lang)}">'), (lang, mid)
            assert mp.page_file(f"methods/{mid}", lang) in PAGES, (lang, mid)
        overview = page.split('<ul class="mlist">', 1)[0]  # сводные списки до списка методов
        assert not re.findall(r'<a href="#[a-z0-9_]+">', overview), lang  # не к карточкам
        assert set(re.findall(r'<a href="(?:/[a-z]{2})?/methods/([a-z0-9_]+)/">', overview)) <= METHOD_IDS
        assert not re.search(r"Подробно →|In detail →|Em detalhe →", page), lang
    assert set(methods_page.GROUP_IDS) == {m.group for m in CATALOG}


@pytest.mark.parametrize("mid,lang", WRITTEN)
def test_method_page_has_sources_block_and_calculator_link(mid: str, lang: str) -> None:
    page, ch = _html(mid, lang), mp.CHROME[lang]
    assert mid in {m.method for m in CATALOG}
    assert 'id="check"' not in page and '<details class="check" id="sources">' in page
    href = f'/?method={mid}&amp;lang={lang}'
    assert page.count(f'<a class="cta" href="{href}">{ch["cta"]}</a>') == 1  # кнопка под источниками
    toc = re.search(r'<aside class="toc".*?</aside>', page, re.S).group(0)
    links = re.findall(r'<a [^>]*href="([^"]+)"', toc)
    assert links[-2:] == [href, static_pages.page_path("methods", lang) + "#" + mid]  # перед «↑ К списку»
    assert page.index('id="sources"') < page.index('class="cta"')


def _alternates(slug: str) -> list[tuple[str, str]]:
    """hreflang страницы метода: все языки (полная или короткая) и x-default — английская."""
    url = lambda code: "https://biostat.app" + static_pages.page_path(slug, code)  # noqa: E731
    return [(x, url(x)) for x in static_pages.LANGS] + [("x-default", url("en"))]


@pytest.mark.parametrize("mid,lang", WRITTEN)
def test_hreflang_and_sitemap_list_every_language(mid: str, lang: str) -> None:
    expected = _alternates(f"methods/{mid}")
    assert re.findall(r'hreflang="([a-z-]+)" href="([^"]+)"', _html(mid, lang)) == expected
    sitemap = (WEB / "public" / "sitemap.xml").read_text(encoding="utf-8")
    loc = "https://biostat.app" + static_pages.page_path(f"methods/{mid}", lang)
    entry = re.search(rf"<loc>{re.escape(loc)}</loc>(.*?)</url>", sitemap, re.S)
    assert entry, (mid, lang)
    assert re.findall(r'hreflang="([a-z-]+)" href="([^"]+)"', entry.group(1)) == expected


def test_sitemap_lists_the_symbols_page_in_every_written_language() -> None:
    sitemap = (WEB / "public" / "sitemap.xml").read_text(encoding="utf-8")
    for lang in mp.LANGS:
        loc = f"<loc>https://biostat.app{static_pages.page_path('methods/symbols', lang)}</loc>"
        assert (loc in sitemap) == bool(mp.available(lang)), lang


def test_symbols_page_lists_every_key_with_pages() -> None:
    page = PAGES[mp.page_file("methods/symbols", "ru")]
    symbols = json.loads(mp.SYMBOLS.read_text(encoding="utf-8"))
    assert page.count("<tr><td>") == len(symbols)
    assert '<a href="/ru/methods/one_way_anova/#symbols">Однофакторный ANOVA</a>' in page


def test_katex_is_an_exact_dev_dependency_only() -> None:
    pkg = json.loads((WEB / "package.json").read_text(encoding="utf-8"))
    assert pkg["devDependencies"]["katex"] == "0.16.11" and "katex" not in pkg["dependencies"]


def _node() -> str | None:
    return shutil.which("node")


def _widget(script: str) -> dict:
    """Выполнить groups-split.js в node (vm, как CommonJS) и вернуть JSON из script."""
    runner = ("const fs=require('fs'),vm=require('vm');const ctx={module:{exports:{}}};"
              f"vm.runInNewContext(fs.readFileSync({json.dumps(str(WIDGET_JS))},'utf8'),ctx);"
              f"const api=ctx.module.exports;{script}")
    done = subprocess.run([_node(), "-e", runner], capture_output=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


def _widget_data(page: str) -> dict:
    attrs = dict(re.findall(r'data-(groups|df|highlight|y|focus)="([^"]+)"', page))
    return {k: json.loads(html_lib.unescape(v)) for k, v in attrs.items()}


@pytest.mark.skipif(_node() is None, reason="нужен node")
def test_widget_p_matches_scipy_at_start() -> None:
    from scipy import stats

    d = _widget_data(_html("one_way_anova"))
    out = _widget(f"const s=api.stats({json.dumps(d['groups'])},{json.dumps(d['df'])},1,1);"
                  "console.log(JSON.stringify({F:s.F,p:s.p}));")
    expected = stats.f.sf(out["F"], *d["df"])
    assert out["p"] == pytest.approx(2.72e-7, rel=0.01) and out["p"] == pytest.approx(expected, rel=0.01)


@pytest.mark.skipif(_node() is None, reason="нужен node")
def test_static_svg_is_the_scripts_start_position() -> None:
    """SVG без JS (генератор) совпадает с раскладкой скрипта при исходных ползунках."""
    page = _html("one_way_anova")
    d = _widget_data(page)
    lay = _widget(f"console.log(JSON.stringify(api.layout({json.dumps(d['groups'])},{json.dumps(d['df'])},"
                  f"{json.dumps(d['y'])},{json.dumps(d['highlight'])},1,1)));")
    dots = re.findall(r'class="gs-dot" data-g="(\d+)" data-j="(\d+)" cx="([\d.]+)" cy="([\d.]+)"', page)
    for g, j, cx, cy in dots:
        ref = lay["dots"][int(g)][int(j)]
        assert float(cx) == pytest.approx(ref["cx"], abs=0.01) and float(cy) == pytest.approx(ref["cy"], abs=0.01)
    grand = re.search(r'class="gs-grand"[^>]* y1="([\d.]+)"', page).group(1)
    assert float(grand) == pytest.approx(lay["grandY"], abs=0.01) and len(dots) == 18


def test_widget_script_has_no_storage_or_network() -> None:
    src = WIDGET_JS.read_text(encoding="utf-8")
    for api in ("localStorage", "sessionStorage", "cookie", "fetch", "XMLHttpRequest", "eval(", "innerHTML"):
        assert api not in src, api
    assert "prefers-reduced-motion" in (WEB / "public" / "methods" / "assets" / "method.css").read_text(encoding="utf-8")



# --- Виджет Уэлча ----------------------------------------------------------------------------

def _welch_start() -> tuple[dict, dict]:
    page = _html("welch_anova")
    d = _widget_data(page)
    n = len(d["groups"][d["focus"]]["y"])
    out = _widget(f"const g={json.dumps(d['groups'])};"
                  f"const s=api.welchStats(g,{d['focus']},1,1,{n});"
                  f"const l=api.welchLayout(g,{d['focus']},{json.dumps(d['y'])},1,1,{n});"
                  "console.log(JSON.stringify({s:s,l:l}));")
    return d, out


@pytest.mark.skipif(_node() is None, reason="нужен node")
def test_welch_widget_starts_at_the_core_result() -> None:
    """Обычный F и F Уэлча скрипта по сводкам групп = ядро (one_way_anova, welch_anova)."""
    import method_examples as me

    _, out = _welch_start()
    v = me.example_values("welch_anova", CONTENTS["welch_anova"]["example"])
    c, w = out["s"]["classic"], out["s"]["welch"]
    assert [c["F"], c["df2"]] == [pytest.approx(v["F_classic"]), v["df_classic_within"]]
    assert c["p"] == pytest.approx(v["p_classic"], rel=1e-3)
    assert [w["F"], w["df2"]] == [pytest.approx(v["F"]), pytest.approx(v["df_within"])]
    assert w["p"] == pytest.approx(v["p"], rel=1e-3)


@pytest.mark.skipif(_node() is None, reason="нужен node")
def test_welch_widget_static_svg_is_the_scripts_start() -> None:
    page = _html("welch_anova")
    _, out = _welch_start()
    lay = out["l"]
    dots = re.findall(r'class="gs-dot" data-g="(\d+)" data-j="(\d+)" cx="([\d.]+)" cy="([\d.]+)"', page)
    assert len(dots) == sum(len(a) for a in lay["dots"])
    for g, j, cx, cy in dots:
        ref = lay["dots"][int(g)][int(j)]
        assert float(cx) == pytest.approx(ref["cx"], abs=0.01) and float(cy) == pytest.approx(ref["cy"], abs=0.01)
    for cls, key in (("gw-grand", "grandY"), ("gw-wmean", "wmeanY")):
        y = re.search(rf'class="{cls}"[^>]* y1="([\d.]+)"', page).group(1)
        assert float(y) == pytest.approx(lay[key], abs=0.01)
    shares = re.findall(r'class="bar gw-share" data-g="(\d+)" style="width:([\d.]+)%', page)
    for g, width in shares:
        assert float(width) == pytest.approx(max(1, 100 * out["s"]["shares"][int(g)]), abs=0.01)


@pytest.mark.skipif(_node() is None, reason="нужен node")
def test_welch_widget_n_slider_keeps_mean_and_sd() -> None:
    """Ползунок n меняет только n группы: среднее и SD те же, бледнеют точки с номера n."""
    d, _ = _welch_start()
    out = _widget(f"const g={json.dumps(d['groups'])};const a=api.welchStats(g,{d['focus']},1,1,10),"
                  f"b=api.welchStats(g,{d['focus']},1,1,3),l=api.welchLayout(g,{d['focus']},[0,40],1,1,3);"
                  "console.log(JSON.stringify({a:a.means,b:b.means,na:a.ns,nb:b.ns,"
                  f"faded:l.dots[{d['focus']}].map(x=>x.faded)}}));")
    assert out["a"] == out["b"] and out["nb"][d["focus"]] == 3 and out["na"][d["focus"]] == 10
    assert out["faded"] == [False] * 3 + [True] * 7


# --- Пример страницы и карта ---------------------------------------------------------------

# Листья по умолчанию своей развилки: положительного сигнала за них нет, карта приводит
# туда, когда ни один сигнал не уводит в сторону.
DEFAULT_METHODS = {"one_way_anova", "two_sample_t", "paired_t"}

# Листья, которые пользователь выбирает сам — шаг «После ANOVA» (B5), разбор взаимодействия
# (B2.simple), цель «доказать отсутствие различий» (B6), диагностика (DIAG), несколько откликов
# по отдельности (R2.batch): сигнал за них
# не обязателен, но ни один сигнал на данных примера не должен уводить к соседу.
MONTHS = list(range(1, 13))  # месяцы 1–12 примера температуры (Welham, Table 17.5)
CHOICE_METHODS = {"gge_biplot", "ammi_analysis", "treatment_means", "tukey_hsd", "mean_comparisons", "equivalence_test", "bartlett_test",
                  "one_sample_t", "one_sample_wilcoxon", "mean_ci", "one_proportion", "two_proportions",
                  "mcnemar_test", "simple_linear_regression", "regression_details", "inverse_prediction",
                  "regression_diagnostics", "regression_cross_validation", "pearson_correlation",
                  "spearman_correlation", "describe_all", "describe_by_group", "frequency_table",
                  "normality_test", "chi2_goodness_of_fit", "anova_residuals",
                  "x_transform_regression", "polynomial_regression", "smooth_curve",
                  "nonlinear_regression", "curve_comparison", "model_cross_validation",
                  "blocked_regression", "response_surface", "simple_effects", "treatment_contrasts",
                  "glm_analysis", "curve_in_blocks", "nonlinear_in_blocks",
                  "scheffe_test", "replication_power", "batch_group_comparison",
                  "principal_components", "manova", "discriminant_analysis", "cluster_analysis", "strip_plot_anova",
                  "stability_regression", "heritability", "path_analysis"}

# Планирование без данных (гл. 19): пример задаётся компонентами дисперсии и схемами, сигналов карты
# нет — лист выбирают на развилке «Планирование опыта» (catalog: метод без слотов).
NO_DATA_METHODS = {"sampling_scheme_power", "replication_plan", "split_plot_plan"}


def _fired_methods(fired: dict, nodes: dict, targets: dict) -> set[str]:
    """Методы, к которым ведёт сработавший сигнал, в порядке resolveTargets (web/src/mapState.ts)."""
    params = fired.get("message", {}).get("params") or {}
    s = fired["suggests"]
    if params.get("branch"):
        return _leaf_methods(params["branch"], nodes)
    if params.get("method"):
        return {params["method"]}
    if s in nodes:
        return _leaf_methods(s, nodes)
    if s in METHOD_IDS:
        return {s}
    slots = targets.get(f"{s}#{params['variant']}") if params.get("variant") else None
    return {m for nid in (slots if slots is not None else targets.get(s, [])) for m in _leaf_methods(nid, nodes)}


def _example_signals(cfg: dict) -> list[dict]:
    """Сигналы карты на колонках, которые использует страница: отклик, фактор, у RCBD — блок.

    levels — только эти уровни фактора. Роли — как в сценариях карты.
    """
    import method_examples as me
    from core.validation.parser import parse_file
    from core.validation.recognize import recognize

    example = me.load_example(cfg["data"])
    if "count" in cfg:  # таблица частот: строки наблюдений; роли — как в форме метода
        slots = [k for k in ("response", "group", "first", "second", "factor_a", "factor_b") if k in cfg]
        names = [cfg[k] for k in slots]
        rows = [tuple(r) for r in me.expanded(cfg, names)]
        roles = {{"response": "value"}.get(k, k): cfg[k] for k in slots}
    elif "rater_a" in cfg:  # два наблюдателя: колонки видны по именам, роли не назначены
        names, roles = [cfg["rater_a"], cfg["rater_b"]], {}
        rows = list(zip(*[me.column(example, n) for n in names]))
    elif "measures" in cfg:  # приборы и наблюдатели, числа: колонки видны по именам
        names, roles = cfg["measures"].split(", "), {}
        rows = list(zip(*[me.column(example, n) for n in names]))
    elif "condition" in cfg and "response" in cfg:  # «да/нет» у одних объектов в нескольких условиях
        roles = {k: cfg[k] for k in ("response", "condition", "subject")}
        names = list(roles.values())
        rows = list(zip(*[me.column(example, n) for n in names]))
    elif "event" in cfg:  # время до события: время, колонка события, группа
        roles = {k: cfg[k] for k in ("value", "event", "group", "unit") if k in cfg}
        names = list(roles.values()) + ([cfg["covariates"]] if "covariates" in cfg else [])
        rows = list(zip(*[me.column(example, n) for n in names]))
    elif "limit" in cfg:  # предел обнаружения: отклик с ячейками «<0.05» — текстом, как в файле
        roles = {k: cfg[k] for k in ("value", "group")}
        names = list(roles.values())
        rows = list(zip(*[me.column(example, n) for n in names]))
    elif "column" in cfg:  # одна выборка: одна числовая колонка в роли отклика
        names, roles = [cfg["column"]], {"value": cfg["column"]}
        rows = [(repr(v),) for v in me.numbers(me.column(example, cfg["column"]))]
    elif "columns" in cfg:  # весь файл (describe_all): колонки без ролей
        names, roles = list(cfg["columns"].values()), {}
        rows = list(zip(*[[repr(v) for v in me.numbers(me.column(example, n))] for n in names]))
    elif "x" in cfg:  # регрессия: x и y — роли формы методов регрессии; группы или блоки — метки
        names, roles = [cfg["x"], cfg["y"]], {"x": cfg["x"], "y": cfg["y"]}
        cols = [[repr(v) for v in me.numbers(me.column(example, n))] for n in names]
        for slot in ("group", "block"):  # как в сценариях карты S30 и S31
            if slot in cfg:
                names.append(cfg[slot])
                cols.append(me.column(example, cfg[slot]))
                roles[slot] = cfg[slot]
        if "covariates" in cfg:  # частная корреляция: третья переменная видна карте, роли у неё нет
            names.append(cfg["covariates"])
            cols.append(me.column(example, cfg["covariates"]))
        if "block" in cfg:
            roles = {"value": cfg["y"], "x": cfg["x"], "block": cfg["block"]}
        rows = list(zip(*cols))
    elif "y" in cfg:  # множественная регрессия: отклик в роли y, x — колонки модели или все
        names = [cfg["y"], *_regressors(cfg, example)]
        roles = {"y": cfg["y"]}
        rows = list(zip(*[[repr(v) for v in me.numbers(me.column(example, n))] for n in names]))
    elif "subject" in cfg:  # повторные измерения: отклик, условие, субъект — как в сценарии S24
        names = [cfg["subject"], cfg["condition"], cfg["response"]]
        cols = [me.column(example, cfg["subject"]), me.column(example, cfg["condition"]),
                [repr(v) for v in me.numbers(me.column(example, cfg["response"]))]]
        rows = list(zip(*cols))
        roles = {"value": cfg["response"], "condition": cfg["condition"], "subject": cfg["subject"]}
    elif "stratum_1" in cfg:  # смешанная модель: факторы и вложенная структура, как в сценарии S40
        slots = [k for k in ("factor_a", "factor_b", "stratum_1", "stratum_2", "trials") if k in cfg]  # GLMM: m
        names = [cfg["response"]] + [cfg[k] for k in slots]
        cols = [[repr(v) for v in me.numbers(me.column(example, cfg["response"]))]]
        rows = list(zip(*cols, *[me.column(example, cfg[k]) for k in slots]))
        roles = {"value": cfg["response"]} | {k: cfg[k] for k in slots}
    elif "categories" in cfg:  # порядковый отклик-метки и фактор, как в сценарии S38
        names = [cfg["response"], cfg["factor_a"]]
        rows = list(zip(me.column(example, cfg["response"]), me.column(example, cfg["factor_a"])))
        roles = {"response": cfg["response"], "factor_a": cfg["factor_a"]}
    elif "factor_a" in cfg:  # два фактора: роли формы факторных методов, как в сценариях S14, S15 и S19
        # split-plot: блок и целая делянка; GLM: число испытаний m (роль trials, как в сценарии S34)
        slots = [k for k in ("block", "whole_plot", "trials") if k in cfg]
        names = [cfg["factor_a"], cfg["factor_b"], cfg["response"]] + [cfg[k] for k in slots]
        cols = [me.column(example, cfg["factor_a"]), me.column(example, cfg["factor_b"]),
                [repr(v) for v in me.numbers(me.column(example, cfg["response"]))]]
        rows = list(zip(*cols, *[me.column(example, cfg[k]) for k in slots]))
        roles = {"value": cfg["response"], "factor_a": cfg["factor_a"], "factor_b": cfg["factor_b"]}
        roles |= {k: cfg[k] for k in slots}
    elif "before" in cfg:  # пары до/после: две числовые колонки, роли формы парных методов
        names, roles = [cfg["before"], cfg["after"]], {"before": cfg["before"], "after": cfg["after"]}
        cols = [[repr(v) for v in me.numbers(me.column(example, n))] for n in names]
        rows = list(zip(*cols))
    elif "variables" in cfg:  # PCA: числовые колонки без ролей
        names = list(example["columns"])
        rows, roles = [list(r) for r in example["rows"]], {}
    elif "responses" in cfg:  # пакетный режим: фактор в роли group и отклики без роли
        names = [cfg["factor"], *(n.strip() for n in cfg["responses"].split(","))]
        cols = [me.column(example, names[0])] + [[repr(v) for v in me.numbers(me.column(example, n))]
                                                  for n in names[1:]]
        rows, roles = list(zip(*cols)), {"group": cfg["factor"]}
    else:  # отклик и фактор; структура — блоки, делянки (unit), ряды и колонки (col), члены групп; ковариата
        main = "member" if "member" in cfg else "factor"
        slots = [k for k in ("block", "unit", "row", "col", "group", "covariate") if k in cfg and k != main]
        names = [cfg[main], cfg["response"]] + [cfg[k] for k in slots]
        cols = [me.column(example, n) for n in names]
        cols[1] = [repr(v) for v in me.numbers(cols[1])]
        rows = [r for r in zip(*cols) if r[0] in cfg.get("levels", [r[0]])]
        first = {"member": "member", "factor": "factor_a" if "row" in cfg else "group"}[main]
        roles = {"value": cfg["response"], first: cfg[main]} | {{"col": "column"}.get(k, k): cfg[k] for k in slots}
    text = "\n".join(";".join(r) for r in [names, *rows]) + "\n"
    out = recognize(parse_file(text.encode("utf-8")), roles)
    assert out["errors"] == []
    return out["fired"]


def _regressors(cfg: dict, example: dict) -> list[str]:
    """x множественной регрессии: cfg["variables"], колонки моделей cfg["models"] или все, кроме y."""
    if "variables" in cfg:
        return [n.strip() for n in cfg["variables"].split(",")]
    if "models" in cfg:
        terms = [t.strip() for m in cfg["models"].split("|") for t in m.split("+")]
        return list(dict.fromkeys(terms))
    return [c for c in example["columns"] if c != cfg["y"]]


def _picks(fired: list[dict], nodes: dict, targets: dict) -> dict[str, set[str]]:
    """Сигналы, выбирающие лист или предобработку, → их методы.

    Сигнал, ведущий на развилку (B3.1 — «сколько уровней»), не выбирает метод: в её
    поддереве и лист страницы, и все его соседи.
    """
    forks = {k for k, n in nodes.items() if n.get("kind") in ("test", "choice")}
    return {f["id"]: _fired_methods(f, nodes, targets) for f in fired
            if not set(_target_nodes(f, nodes, targets)) <= forks}


def _target_nodes(fired: dict, nodes: dict, targets: dict) -> list[str]:
    """Узлы, на которые ведёт сигнал: branch, сам узел или слот targets (с вариантом)."""
    params = fired.get("message", {}).get("params") or {}
    s = fired["suggests"]
    if params.get("branch"):
        return [params["branch"]]
    if s in nodes or s in METHOD_IDS or params.get("method"):
        return [s]  # метод (или params.method) — не развилка
    variant = targets.get(f"{s}#{params['variant']}") if params.get("variant") else None
    return variant if variant is not None else targets.get(s, [s])


def _strong_route(mid: str) -> bool:
    """Есть ли сильный сигнал, ведущий к методу mid: вызов Signal(...) с силой strong (явной или
    правила), который ведёт к mid — через params.method или, без него, целью правила (метод, узел,
    слот targets). Правило без вызовов (расчётное) — по своей силе. Сигнал, который ведёт только на
    развилку (R2.3 → «Доля»), пути к листу не даёт — как в _picks."""
    import core.validation.recognizers  # noqa: F401
    import signal_variants
    from core.validation.recognize import REGISTRY, STRONG

    nodes, targets = mp.tree_nodes(), json.loads(mp.TREE.read_text(encoding="utf-8"))["targets"]
    forks = {k for k, n in nodes.items() if n.get("kind") in ("test", "choice")}
    suggests = {r.id: r.suggests for r in REGISTRY}

    def at_fork(rid: str, variant: str | None = None) -> bool:  # как _picks: развилка метод не выбирает
        s = suggests[rid]
        if s in METHOD_IDS:
            return False
        ids = targets.get(f"{s}#{variant}") if variant else None
        return set(ids if ids is not None else targets.get(s, [s])) <= forks

    rules, calls = {r.id: r.strength for r in REGISTRY}, signal_variants.all_calls()
    with_calls = {c.rule for c in calls}
    if any(s == STRONG and rid not in with_calls and not at_fork(rid)
           and mid in _suggested_methods(rid, literals=False) for rid, s in rules.items()):
        return True
    return any((c.strength or rules[c.rule]) == STRONG
               and (c.method == mid if c.method else
                    not at_fork(c.rule, c.variant) and mid in _suggested_methods(c.rule, literals=False))
               for c in calls if c.rule in rules)


def test_strong_route_follows_the_signal_strength() -> None:
    """Сильный путь — по силе вызова Signal(...), а не правила: B0.5 объявлен сильным, но к Фридману
    ведёт его вариант scores с strength=HINT, как B4.6#blocks; к rm_anova и смешанной модели — сильные."""
    assert _strong_route("rm_anova") and _strong_route("mixed_model") and _strong_route("ancova")
    assert not _strong_route("friedman") and not _strong_route("kruskal_wallis")


def test_strong_route_ignores_signals_that_stop_at_a_fork() -> None:
    """Сигнал, ведущий на развилку, метод не выбирает (_picks): R2.1, R2.3 и R2.9 сильные, но ведут
    на развилку «Доля» G1. К GLMM ведёт только подсказка G.4, к регрессии счётов — сильный R2.6#half."""
    assert not _strong_route("glmm_analysis") and _strong_route("count_regression")


@pytest.mark.parametrize("mid", sorted(m for m, c in CONTENTS.items() if "example" in c))
def test_example_data_lead_the_map_to_the_method(mid: str) -> None:
    """На данных примера карта выбирает метод страницы; у листа по умолчанию — никуда не уводит.

    Сигнал должен быть сильным, если сильный путь к методу в REGISTRY есть; к Краскелу–Уоллису
    ведёт только подсказка B4.8 (баллы). Пример без данных (NO_DATA_METHODS) сигналов не даёт.
    """
    from core.validation.recognize import STRONG

    assert ("data" not in CONTENTS[mid]["example"]) == (mid in NO_DATA_METHODS)
    if mid in NO_DATA_METHODS:
        return
    nodes, targets = mp.tree_nodes(), json.loads(mp.TREE.read_text(encoding="utf-8"))["targets"]
    fired = _example_signals(CONTENTS[mid]["example"])
    picks = _picks(fired, nodes, targets)
    if mid in DEFAULT_METHODS:  # B4.2 у t-теста ведёт на тот же лист (вариант Уэлча) — не уход
        assert all(not ms or mid in ms for ms in picks.values()), picks
        return
    if mid in CHOICE_METHODS:
        # Полосы по данным не отличить от факторного опыта в блоках: карта честно ведёт туда,
        # и страница говорит об этом в «Проверках» (сигнал B1.2).
        # Путевой анализ — то же: таблица не говорит, предсказывать отклик или раскладывать корреляции.
        same_data = {"strip_plot_anova": {"factorial_anova"},
                     "path_analysis": {"multiple_regression", "regression_subsets"}}.get(mid, set())
        neighbours = {n["method"] for n in CONTENTS[mid]["ru"]["neighbours"]} - same_data
        assert not any(ms & neighbours for ms in picks.values()), picks
        return
    need_strong = _strong_route(mid)
    assert any(mid in picks.get(f["id"], ()) and (f["strength"] == STRONG or not need_strong)
               for f in fired), picks


@pytest.mark.parametrize("sid", ["S04", "S07", "S08", "S09", "S12", "S13", "S21", "S37", "S38"])
def test_training_sets_are_copies_of_map_scenarios(sid: str) -> None:
    """content/examples/scenario_<sid>.json — колонки сценария карты без изменений."""
    import method_examples as me
    from tests.map_scenarios import SCENARIOS

    columns = next(s for s in SCENARIOS if s["id"] == sid)["columns"]
    example = me.load_example(f"scenario_{sid.lower()}")
    assert example["columns"] == list(columns)
    for name, values in columns.items():
        got = me.column(example, name)
        numeric = all(isinstance(v, (int, float)) for v in values)
        assert (me.numbers(got) if numeric else got) == ([float(v) for v in values] if numeric else values)


@pytest.mark.parametrize("name, module, attr", [("welham_calcium", "tests.test_treatment_means", "CALCIUM"),
                                                ("welham_lupin", "tests.test_multcomp", "_lupin"),
                                                ("welham_biomass", "tests.test_power", "BIOMASS"),
                                                ("witte_spread", "tests.witte_data", "SPREAD")])
def test_book_sets_are_copies_of_book_tests(name: str, module: str, attr: str) -> None:
    """Книжные наборы примеров — те же числа, что в book-тестах ядра."""
    import importlib

    import method_examples as me

    src, example = getattr(importlib.import_module(module), attr), me.load_example(name)
    cols = [me.column(example, c) for c in example["columns"]]
    if isinstance(src, dict):  # {вариант: значения}; ключ-кортеж факторов → «S × 200 × 60»
        label = lambda k: " × ".join(k) if isinstance(k, tuple) else k  # noqa: E731
        assert list(zip(cols[0], me.numbers(cols[1]))) == [(label(k), float(v)) for k, vs in src.items() for v in vs]
    else:  # функция → (отклик, вариант, блок)
        y, g, b = src()
        assert [cols[0], me.numbers(cols[1]), cols[2]] == [g, y, b]


@pytest.mark.parametrize("name, attr, rows", [
    ("witte_coin", "COIN_19_11", lambda d: list(zip(*d))),
    ("witte_letters", "LETTERS_19_6", lambda d: list(zip(*d))),
    ("agresti_approval", "AGRESTI_10_1",
     lambda d: list(zip(["y", "y", "n", "n"], ["y", "n", "y", "n"], d))),
])
def test_count_tables_are_copies_of_their_sources(name: str, attr: str, rows) -> None:
    """Таблицы частот примеров долей — те же строки, что в tests/test_proportions.py."""
    import method_examples as me
    from tests import test_proportions

    example = me.load_example(name)
    expected = [[str(v) for v in r] for r in rows(getattr(test_proportions, attr))]
    assert example["rows"] == expected


@pytest.mark.parametrize("name, columns", [
    ("witte_epo", {"EPO": ("tests.witte_data", "EPO_X1"), "контроль": ("tests.witte_data", "EPO_X2")}),
    ("skewed_pairs", {"before": ("tests.map_scenarios", "skewed_pairs"), "after": ("tests.map_scenarios", "skewed_pairs")}),
    ("welham_wheat", {"урожай": ("tests.test_welham_ch2", "WHEAT_COMMERCIAL")}),
    ("welham_triticum", {c: ("tests.book_ch12_data", "triticum_columns") for c in ("длина", "масса")}),
    ("welham_airtemp", {c: ("tests.book_ch12_data", "airtemp_columns") for c in ("ртутный", "термистор")}),
    ("welham_willow", {"длина": ("tests.test_correlation", "LENGTH"), "ширина": ("tests.test_correlation", "WIDTH")}),
    ("witte_cards", {"отправлено": ("tests.witte_data", "CARDS_SENT"), "получено": ("tests.witte_data", "CARDS_RECEIVED")}),
    ("witte_weights", {"вес": ("tests.witte_data", "WEIGHTS")}),
    ("welham_olsen", {"Olsen P": ("tests.book_ch17_data", "OLSEN_P"), "урожай": ("tests.book_ch17_data", "YIELD")}),
    ("welham_temperature", {"месяц": ("tests.test_method_pages", "MONTHS"),
                            "температура": ("tests.book_ch17_data", "TEMPERATURE")}),
    ("welham_triticum_traits", {c: ("tests.book_ch12_data", "triticum_traits_columns")
                                for c in ("масса", "длина", "диаметр", "влажность", "твёрдость")}),
    ("welham_examine", {c: ("tests.book_ch14_data", "examine_columns") for c in EXAMINE_COLUMNS}),
    ("welham_forest", {c: ("tests.book_ch15_data", "forest_columns")
                       for c in ("тип", "густота", "диаметр", "ln густоты", "ln диаметра")}),
    ("welham_forage", {c: ("tests.book_ch15_data", "forage_columns") for c in ("блок", "азот", "урожай")}),
    ("welham_cotton", {c: ("tests.book_ch17_data", "cotton_columns") for c in ("гербицид", "инсектицид", "биомасса")}),
    ("welham_beetles", {c: ("tests.test_factorial", "beetles_columns") for c in ("вид", "скрещивание", "яйца")}),
    ("witte_smoke", {c: ("tests.witte_data", "smoke_columns") for c in ("толпа", "опасность", "минуты")}),
    ("welham_cross", {c: ("tests.test_unbalanced", "cross_columns") for c in ("мать", "отец", "рост корня")}),
    ("welham_brassica", {c: ("tests.test_factorial", "brassica_columns")
                         for c in ("повтор", "вид", "изолят", "устойчивых", "проростков", "процент")}),
    ("welham_potato_rows", {c: ("tests.test_blocking", "potato_rows_columns")
                            for c in ("блок", "вариант", "делянка", "урожай")}),
    ("welham_lupin_ls", {c: ("tests.test_designs", "lupin_ls_columns")
                         for c in ("ряд", "колонка", "вариант", "почва", "вода", "высота")}),
    ("welham_competition", {c: ("tests.test_designs", "competition_columns")
                            for c in ("блок", "делянка", "орошение", "сорняк", "урожай")}),
    ("welham_tgw", {c: ("tests.book_ch15_data", "tgw_columns")
                    for c in ("регулятор", "сорт", "вариант", "повреждение", "масса 1000 зёрен")}),
    ("witte_noise", {c: ("tests.witte_data", "noise_columns") for c in ("субъект", "условие", "понимание")}),
    ("biostat_tasting", {c: ("tests.test_friedman", "tasting_columns") for c in ("дегустатор", "сорт", "балл")}),
    ("welham_voltage", {c: ("tests.test_contrasts", "voltage_columns") for c in ("повтор", "напряжение", "Km")}),
    ("witte_sleep", {c: ("tests.witte_data", "sleep_columns") for c in ("без сна", "агрессия")}),
    ("welham_ladybird", {c: ("tests.book_ch18_data", "ladybird_columns")
                         for c in ("ряд", "пол", "жертва", "съедено", "предложено")}),
    ("biostat_fertilizer", {c: ("tests.test_curve_designs", "fertilizer_columns") for c in ("блок", "азот", "урожай")}),
    ("biostat_strip", {c: ("tests.test_strip_plot", "strip_columns") for c in ("блок", "азот", "сорт", "урожай")}),
    ("biostat_bloom", {c: ("tests.kendall_example", "bloom_columns") for c in ("год", "цветение")}),
    ("biostat_worms", {c: ("tests.partial_example", "worm_columns") for c in ("черви", "урожай", "органика")}),
    ("biostat_buy", {c: ("tests.cochran_example", "tasting_answers") for c in ("дегустатор", "сорт", "купил бы")}),
    ("biostat_moisture", {c: ("tests.bland_example", "moisture_columns") for c in ("прибор", "лаборатория")}),
    ("biostat_firmness", {c: ("tests.icc_example", "firmness_columns") for c in ("прибор 1", "прибор 2", "прибор 3")}),
    ("biostat_raters", {c: ("tests.kappa_example", "rater_columns") for c in ("эксперт А", "эксперт Б")}),
    ("biostat_yearly", {c: ("tests.serial_example", "yearly_columns") for c in ("год", "урожай")}),
    ("biostat_residues", {c: ("tests.censored_example", "residue_columns") for c in ("срок", "остаток")}),
    ("biostat_beetles", {c: ("tests.cox_data", "beetle_columns") for c in ("чашка", "обработка", "масса", "дни", "погиб")}),
    ("gehan_leukemia", {c: ("tests.survival_data", "gehan_columns") for c in ("группа", "недели", "событие")}),
    ("biostat_augmented", {c: ("tests.augmented_data", "augmented_columns") for c in ("блок", "сорт", "урожай")}),
    ("biostat_lattice", {c: ("tests.lattice_data", "lattice_columns")
                         for c in ("повторность", "блок", "сорт", "урожай")}),
    ("biostat_leafspot", {c: ("tests.test_beta_regression", "leafspot_columns")
                          for c in ("блок", "фунгицид", "сорт", "поражение %")}),
    ("lme4_cbpp", {c: ("tests.test_glmm", "cbpp_columns") for c in ("стадо", "период", "случаи", "голов")}),
    ("welham_fse", {c: ("tests.book_ch16_data", "fse_columns")
                    for c in ("ферма", "поле", "год", "вариант", "сорняки", "банк семян")}),
])
def test_column_sets_are_copies_of_their_sources(name: str, columns: dict) -> None:
    """Наборы по колонкам — те же числа, что в данных тестов (список или функция → колонки)."""
    import importlib

    import method_examples as me

    example = me.load_example(name)
    assert example["columns"] == list(columns)
    for col, (module, attr) in columns.items():
        src = getattr(importlib.import_module(module), attr)
        values = src()[col] if callable(src) else src
        if all(isinstance(v, str) for v in values):  # метки групп и блоков
            assert me.column(example, col) == values, col
            continue
        assert me.numbers(me.column(example, col)) == [float(v) for v in values], col


def test_signal_variants_on_pages_exist() -> None:
    """id#variant в соседях и проверках — есть Signal(...) с этим вариантом и текст в treeLabels.json."""
    import signal_variants

    calls = signal_variants.rule_calls()
    labels = json.loads((ROOT / "web" / "src" / "treeLabels.json").read_text(encoding="utf-8"))["ru"]["rec"]
    used = {s for c in CONTENTS.values() if "ru" in c
            for block in (c["ru"].get("neighbours", []), c["ru"].get("checks", [])) for item in block
            for s in item["signals"] if "#" in s}
    assert used, "варианты на страницах не используются — тест ничего не проверяет"
    for key in used:
        assert key in calls and key in labels, key


def test_variant_strength_comes_from_the_signal_call() -> None:
    """Явная strength= у Signal(...) варианта, иначе сила правила (B4.8#blocks)."""
    s = mp.signal_strengths()
    assert [s["B4.5"], s["B4.5#blocks"], s["B4.6"], s["B4.6#blocks"]] == ["strong", "hint", "strong", "hint"]
    assert [s["B4.3"], s["B4.3#three"], s["B4.8#blocks"]] == ["strong", "hint", "hint"]


def test_number_formats() -> None:
    """⟦p⟧ — правило сайта; rel — P со знаком; sci1 — мантисса·10^k; grp — тройки цифр."""
    sub = mp.substitute
    assert sub("⟦p⟧ ⟦p:rel⟧", {"p": 2e-4}) == "< 0.001 < 0.001"
    assert sub("⟦p:rel⟧", {"p": 0.0123}) == "= 0.012"
    assert sub("⟦x:sci1⟧", {"x": 2.72e-7}) == "2.7·10⁻⁷"
    assert sub("⟦x:sci1⟧", {"x": 2.72e-7}, tex=True) == "2.7\\cdot10^{-7}"
    assert sub("⟦n:grp⟧", {"n": 17153136}) == "17 153 136"


def test_no_equals_before_less_than() -> None:
    """«P = < 0.001» — ошибка подстановки: для P ниже порога — ⟦p:rel⟧."""
    for mid, lang in WRITTEN:
        text = re.sub(r"<[^>]+>", " ", _html(mid, lang))
        assert not re.search(r"=\s*(&lt;|<)\s*0\.001", text), (mid, lang)


# --- M3: переводы en и pt ------------------------------------------------------------------

PLACEHOLDER = re.compile(r"⟦[^⟧]+⟧")
METHOD_LINK = re.compile(r"\]\(method:([a-z0-9_]+)\)")
SIGNAL = re.compile(r"`([^`]+)`")
INLINE_TEX = re.compile(r"\$([^$]+)\$")
TEX_TEXT = re.compile(r"\\text\{[^{}]*\}")
PAGE_REF = re.compile(r"(Welham|Witte)|(?:стр\.|p\.)\s*(\d+(?:–\d+)?(?:\s*(?:\([^()]*\))?\s*,\s*\d+(?:–\d+)?)*)")
TAG = re.compile(r"\[([^\[\]]*(?:BioStat|предл\.|proposed|proposta)[^\[\]]*)\](?!\()")
PROPOSED = re.compile(r"^(?:предл\.|proposed|proposta):\s*")


def _leaves(node, path: str = "") -> dict[str, str]:
    """Все строки блока языка: путь (ключи и индексы) → текст."""
    if isinstance(node, dict):
        return {k: v for key, val in node.items() for k, v in _leaves(val, f"{path}/{key}").items()}
    if isinstance(node, list):
        return {k: v for i, val in enumerate(node) for k, v in _leaves(val, f"{path}[{i}]").items()}
    return {path: node}


def _source_refs(text: str) -> list[tuple[str, str]]:
    """Источники строки: страницы Welham и Witte, метки [предл.: …] и [BioStat …]."""
    refs, author = [], "Welham"
    for name, pages in PAGE_REF.findall(text):
        if name:
            author = name
            continue
        refs += [(author, r) for r in re.findall(r"\d+(?:–\d+)?", re.sub(r"\([^()]*\)", "", pages))]
    for tag in TAG.findall(text):
        kind = None
        for item in (x.strip() for x in tag.split(";")):
            if item.startswith("BioStat"):
                kind = "BioStat"
                refs.append(("BioStat", " ".join(re.findall(r"\d+(?:-\d+)?", item))))
            elif PROPOSED.match(item) or kind == "proposed":
                kind = "proposed"
                refs.append(("proposed", PROPOSED.sub("", item)))
    return sorted(refs)


def _markers(text: str) -> tuple:
    """То, что перевод не меняет: подстановки, ссылки на методы, сигналы, формулы, источники."""
    tex = sorted(TEX_TEXT.sub(r"\\text{}", t) for t in INLINE_TEX.findall(text))
    # слово для нуля (⟦n:0=нет⟧) переводится вместе с текстом — сравнивается только имя и формат
    holders = sorted(re.sub(r":0=[^⟧]*", ":0=", h) for h in PLACEHOLDER.findall(text))
    return (holders, METHOD_LINK.findall(text), sorted(SIGNAL.findall(text)),
            tex, _source_refs(text))


@pytest.mark.parametrize("mid,lang", TRANSLATED)
def test_translation_keeps_the_structure_of_ru(mid: str, lang: str) -> None:
    """Перевод, а не новый текст: те же поля и пункты, соседи, сигналы, символы."""
    ru, t = _leaves(CONTENTS[mid]["ru"]), _leaves(CONTENTS[mid][lang])
    assert set(t) == set(ru)
    same = [k for k in ru if re.search(r"/(method|signals\[\d+\]|symbols\[\d+\])$", k)
            or k.startswith("/example_table/format")]
    assert {k: t[k] for k in same} == {k: ru[k] for k in same}


@pytest.mark.parametrize("mid,lang", TRANSLATED)
def test_translation_keeps_numbers_links_formulas_and_sources(mid: str, lang: str) -> None:
    """В каждой строке — те же ⟦…⟧, ссылки method:, `сигналы`, $TeX$ и источники, что в ru."""
    ru, t = _leaves(CONTENTS[mid]["ru"]), _leaves(CONTENTS[mid][lang])
    for key, text in ru.items():
        if key.endswith("/tex"):
            assert TEX_TEXT.sub(r"\\text{}", t[key]) == TEX_TEXT.sub(r"\\text{}", text), key
        else:
            assert _markers(t[key]) == _markers(text), key


def test_source_refs_parser() -> None:
    text = ("(Welham, стр. 33; Witte, стр. 266–267) Witte & Witte (2017), стр. 244–256 (t), 259–264 (ДИ), 308 "
            "[BioStat; предл.: Ruxton 2006; Zimmerman 2004] [BioStat: имитация, аудит 01] [ссылка](method:x)")
    assert _source_refs(text) == sorted([
        ("Welham", "33"), ("Witte", "266–267"), ("Witte", "244–256"), ("Witte", "259–264"), ("Witte", "308"),
        ("BioStat", ""), ("proposed", "Ruxton 2006"), ("proposed", "Zimmerman 2004"), ("BioStat", "01")])
    en = text.replace("стр.", "p.").replace("предл.", "proposed").replace("имитация, аудит", "simulation, audit")
    assert _source_refs(en) == _source_refs(text)


@pytest.mark.parametrize("mid,lang", TRANSLATED)
def test_translated_page_has_no_russian(mid: str, lang: str) -> None:
    """Ни одной кириллической буквы: ни в тексте, ни в подписях карты, данных и проверки."""
    page = re.sub(r"<annotation[^>]*>.*?</annotation>", "", _html(mid, lang), flags=re.S)
    page = re.sub(r'<a [^>]*lang="ru"[^>]*>Русский</a>', "", page)  # переключатель языка
    assert not re.findall(r".{0,40}[А-Яа-яЁё].{0,40}", page)


def test_example_labels_are_copies_of_example_data_words() -> None:
    src = (WEB / "src" / "exampleData.ts").read_text(encoding="utf-8")
    example = json.loads((mp.CONTENT / "examples" / "field_trial.json").read_text(encoding="utf-8"))
    for lang in ("en", "pt"):
        crops = re.search(lang + r': \{ header: "[^"]+",\s*crops: \{([^}]*)\}', src).group(1)
        assert example["labels"][lang] == dict(re.findall(r'"([^"]+)": "([^"]+)"', crops)), lang


def test_widget_group_names_follow_the_page_language() -> None:
    for lang, names in (("en", ("wheat", "barley", "oats")), ("pt", ("trigo", "cevada", "aveia"))):
        if "one_way_anova" in mp.available(lang):
            page = _html("one_way_anova", lang)
            assert all(f">{n}</text>" in page for n in names), lang


# Написание en и pt по словарю claude/m3-terms.md: страницы, обозначения и интерфейс.
SYMBOLS = json.loads((mp.CONTENT / "symbols.json").read_text(encoding="utf-8"))
UI_FILES = sorted(p for p in (WEB / "src").rglob("*") if p.suffix in (".ts", ".tsx", ".json"))
UI_FILES.append(ROOT / "tools" / "static_pages.py")  # тексты статических страниц (privacy и др.)


def _en_pt_strings() -> dict[str, str]:
    """Строки en и pt: блоки страниц методов и описания обозначений."""
    out = {f"{mid}/{lang}{k}": v for mid, c in CONTENTS.items()
           for lang in ("en", "pt") if lang in c for k, v in _leaves(c[lang]).items()}
    out |= {f"symbols/{sid}/{lang}": s[lang] for sid, s in SYMBOLS.items()
            for lang in ("en", "pt") if isinstance(s, dict) and lang in s}
    return out


def test_studentized_and_type_i_are_capitalized_as_in_welham() -> None:
    """«Studentized» — от фамилии Student (Welham, p. 199), «Type I error» (p. 195–196); pt «erro de tipo I»."""
    texts = _en_pt_strings() | {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in UI_FILES}
    bad = {k: m for k, t in texts.items() if (m := re.findall(r".{0,30}(?:\bstudentiz|\btype I+\b).{0,20}", t))}
    assert not bad


def test_en_uses_american_spelling_of_analyze() -> None:
    """Словарь: en по-американски — analyze / analyzed; «analyses» (мн. ч. от analysis) допустимо."""
    texts = _en_pt_strings() | {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in UI_FILES}
    bad = {k: m for k, t in texts.items() if (m := re.findall(r".{0,30}\banalys(?:e|ed|ing)\b.{0,20}", t, re.I))}
    assert not bad


def test_newman_keuls_error_rate_follows_welham_p199() -> None:
    """Welham, p. 199: ошибку на набор трудно определить, известно лишь, что она больше αs."""
    for lang in mp.LANGS:
        item = next(s for s in CONTENTS["mean_comparisons"][lang]["cons"] if "Newman" in s or "Ньюман" in s)
        assert "$\\alpha_s$" in item and "199" in item, lang


def test_negative_numbers_use_the_minus_sign() -> None:
    """В тексте отрицательные числа — с «−» (U+2212); в TeX — с «-» (минус ставит KaTeX)."""
    assert mp.fmt_value(-0.18, ".2f", tex=False) == "−0.18"
    assert mp.fmt_value(-3.5e-05, "sci1", tex=False) == "−3.5·10⁻⁵"
    assert mp.fmt_value(-0.18, ".2f", tex=True) == "-0.18"
    assert mp.fmt_value(0.18, ".2f", tex=False) == "0.18"


def test_no_hyphen_minus_before_numbers_in_page_text() -> None:
    """Дефис перед числом в видимом тексте страниц методов — бывший минус; диапазоны «1-2» не в счёт."""
    bad = {}
    for page in sorted((WEB / "public").glob("**/methods/*/index.html")):
        text = re.sub(r"<math.*?</math>|<code.*?</code>|<[^>]+>", " ", page.read_text(encoding="utf-8"), flags=re.S)
        hits = re.findall(r"(?:^|[\s(;…=])-\d", html_lib.unescape(text))
        if hits:
            bad[str(page.relative_to(WEB))] = hits
    assert not bad


LIGHT = sorted(m for m, c in CONTENTS.items() if not c["ru"].get("formulas"))


def test_light_format_pages_exist_for_listed_methods_only() -> None:
    """Облегчённый формат (решение владельца 29.11) — только у служебных методов."""
    allowed = {"describe_all", "describe_by_group", "frequency_table", "regression_cross_validation",
               "model_cross_validation", "regression_subsets", "stepwise_selection", "sampling_scheme_power"}
    assert LIGHT and set(LIGHT) <= allowed


@pytest.mark.parametrize("mid", LIGHT)
def test_light_page_has_example_map_and_sources_without_empty_sections(mid: str) -> None:
    """Без формул: раздел «На примере» вместо модели; нет пустых разделов и их пунктов в оглавлении."""
    page, ch = _html(mid), mp.CHROME["ru"]
    t = CONTENTS[mid]["ru"]
    assert f'<section id="model">\n    <h2>{ch["example"]}</h2>' in page and ch["model"] not in page
    for sid, key in (("pros-cons", "pros"), ("assumptions", "assumptions"), ("symbols", "symbols")):
        if not t.get(key):
            assert f'id="{sid}"' not in page and f'href="#{sid}"' not in page
    toc = re.search(r'<aside class="toc".*?</aside>', page, re.S).group(0)
    assert re.findall(r'href="#([^"]+)"', toc) == [sid for sid, _ in mp.toc_entries(t)]
    assert ['idea', 'model', 'map', 'sources'] == [sid for sid, _ in mp.toc_entries(t)]


@pytest.mark.parametrize("mid", sorted(m for m, c in CONTENTS.items() if "example" in c))
def test_value_named_p_is_a_probability(mid: str) -> None:
    """⟦p⟧ без формата выводится как P («< 0.001» или три знака): ключ p — только для P.
    У диагностики число параметров p = 2 печаталось как «2.000»."""
    import method_examples as me

    values = me.example_values(mid, CONTENTS[mid]["example"])
    assert "p" not in values or 0 <= values["p"] <= 1


@pytest.mark.parametrize("name, module, attr, rows", [
    ("witte_blood", "tests.test_goodness_of_fit", "_BLOOD", lambda d: list(zip(*d))),
    ("witte_poison_oak", "tests.test_witte_contingency", "POISON_OAK",
     lambda d: [(a, b, n) for (a, b), n in d.items()]),
])
def test_count_tables_of_chapter_19_are_copies(name: str, module: str, attr: str, rows) -> None:
    """Таблицы частот χ² (Witte, гл. 19) — те же строки, что в book-тестах."""
    import importlib

    import method_examples as me

    expected = [[str(v) for v in r] for r in rows(getattr(importlib.import_module(module), attr))]
    assert me.load_example(name)["rows"] == expected


def _en_only_strings() -> dict[str, str]:
    """Только английские тексты: страницы, обозначения, карта, словарь EN интерфейса, en: сообщений ядра."""
    out = {k: v for k, v in _en_pt_strings().items() if "/en" in k}
    tree = json.loads((WEB / "src" / "treeLabels.json").read_text(encoding="utf-8"))["en"]
    out |= {f"treeLabels{k}": v for k, v in _leaves(tree).items()}
    i18n = (WEB / "src" / "i18n.tsx").read_text(encoding="utf-8")
    out["i18n.tsx/EN"] = i18n[i18n.index("const EN: Dict"):i18n.index("const PT: Dict")]
    messages = (WEB / "src" / "coreMessages.tsx").read_text(encoding="utf-8")
    out["coreMessages.tsx/en"] = "\n".join(re.findall(r"^\s*en: .*$", messages, re.M))
    return out


def test_en_uses_american_spelling_of_center_and_color() -> None:
    """Словарь: en по-американски, как у Welham и на сайте — center, color, favor (pt «centre x» — глагол, не трогаем)."""
    bad = {k: m for k, t in _en_only_strings().items()
           if (m := re.findall(r".{0,30}\b(?:centre|colour|favour)s?\b.{0,20}", t, re.I))}
    assert not bad
