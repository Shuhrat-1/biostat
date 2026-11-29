"""Короткие страницы методов: только из существующих данных, без нового текста.

Для каждого метода каталога и языка, на котором нет полного текста
(content/methods/<id>.json), собирается страница: описание и слоты формы (каталог, catalog_i18n),
настройки формы, путь по карте и соседи на той же развилке (decisionTree.json,
treeLabels.json), источники (methods.json) и переход в калькулятор.

Подсказок карты, ведущих к методу, здесь нет: цель сигнала часто выбирается во
время работы карты (params.method, params.branch), и статически её не определить —
неверное «подсказок нет» хуже, чем ничего. Подсказки — только на полных страницах.
"""

from __future__ import annotations

import html

import method_pages as mp
import static_pages as sp
from core.validation.catalog import CATALOG
from core.validation.catalog_i18n import DESCRIPTIONS, LABELS_MISC, tr

# Методы без слотов колонок, которые считают по всем числовым колонкам файла (а не по форме).
WHOLE_FILE = {"describe_all"}

TEXTS: dict[str, dict[str, str]] = {
    "ru": {"soon": "Подробное объяснение (идея, формулы, сильные и слабые стороны) готовится. "
                   "Пока здесь — что делает метод, что ему нужно и где он на карте.",
           "what": "Что делает метод", "input": "Что нужно в данных",
           "no_data": "Данные не нужны: метод считает по значениям в форме.",
           "all_numeric": "Все числовые колонки файла: выбирать колонки в форме не нужно.",
           "settings": "Настройки в форме метода", "map": "Где метод на карте",
           "paths": "Пути к листьям метода", "siblings": "Соседи на той же развилке"},
    "en": {"soon": "A full explanation (idea, formulas, strengths and weaknesses) is in preparation. "
                   "For now this page shows what the method does, what it needs and where it is on the map.",
           "what": "What the method does", "input": "What the data need",
           "no_data": "No data needed: the method works from the values in the form.",
           "all_numeric": "All numeric columns of the file: no columns to choose in the form.",
           "settings": "Settings in the method form", "map": "Where the method is on the map",
           "paths": "Paths to the method's leaves", "siblings": "Neighbors at the same branch point"},
    "pt": {"soon": "Uma explicação completa (ideia, fórmulas, pontos fortes e fracos) está em preparação. "
                   "Por agora, esta página mostra o que o método faz, de que precisa e onde está no mapa.",
           "what": "O que o método faz", "input": "De que dados precisa",
           "no_data": "Não precisa de dados: o método calcula a partir dos valores do formulário.",
           "all_numeric": "Todas as colunas numéricas do ficheiro: não há colunas a escolher no formulário.",
           "settings": "Opções no formulário do método", "map": "Onde está o método no mapa",
           "paths": "Caminhos até às folhas do método", "siblings": "Vizinhos no mesmo ponto de ramificação"},
}


def short_pages() -> list[tuple[str, str]]:
    """(метод, язык) без полного текста на этом языке — им нужна короткая страница.

    Полный текст пишется сначала на ru, переводы — позже (волнами), поэтому у метода
    может быть полная ru-страница и короткие en и pt: ссылки списка не ведут в 404.
    """
    full = mp.contents()
    return [(m.method, lang) for m in CATALOG for lang in mp.LANGS if lang not in full.get(m.method, {})]


def _leaves(mid: str) -> list[dict]:
    return [n for n in mp.tree_nodes().values() if n.get("method") == mid]


def what_section(mid: str, lang: str) -> str:
    """Описание метода, колонки формы и её настройки — тексты каталога на языке страницы."""
    cat, t, esc = next(m for m in CATALOG if m.method == mid), TEXTS[lang], html.escape
    body = f"    <p>{esc(tr(DESCRIPTIONS, cat.description, lang))}</p>\n    <h3>{esc(t['input'])}</h3>\n"
    slots = [esc(tr(LABELS_MISC, label, lang)) for label in cat.slot_labels.values()]
    empty = t["all_numeric"] if mid in WHOLE_FILE else t["no_data"]
    body += mp._ul(slots) if slots else f"    <p>{esc(empty)}</p>\n"
    settings = [esc(tr(LABELS_MISC, p.label, lang)) for p in cat.params]
    if settings:
        body += f"    <h3>{esc(t['settings'])}</h3>\n" + mp._ul(settings)
    return mp._section("what", t["what"], body)


def _path_html(leaf: str, lang: str) -> str:
    labels = mp.path_labels(leaf, lang)
    spans = "›".join(f'<span class="here">{html.escape(x)}</span>' if i == len(labels) - 1
                     else f"<span>{html.escape(x)}</span>" for i, x in enumerate(labels))
    aria = html.escape(mp.CHROME[lang]["path_aria"])
    return f'    <div class="path" aria-label="{aria}">{spans}</div>\n'


def map_section(mid: str, ctx: mp.Ctx, names: dict[str, str]) -> str:
    """Путь (или пути) к листьям метода и методы-соседи на тех же развилках."""
    t, leaves, nodes = TEXTS[ctx.lang], _leaves(mid), mp.tree_nodes()
    title = mp.CHROME[ctx.lang]["path"] if len(leaves) == 1 else t["paths"]
    body = f"    <h3>{html.escape(title)}</h3>\n" + "".join(_path_html(n["id"], ctx.lang) for n in leaves)
    parents = {n["parent"] for n in leaves}
    near = dict.fromkeys(n["method"] for n in nodes.values()
                         if n.get("parent") in parents and n.get("method") and n["method"] != mid)
    if near:
        links = [mp.method_link(m, html.escape(names[m]), ctx) for m in near]  # списком: в названиях есть запятые
        body += f"    <h3>{html.escape(t['siblings'])}</h3>\n" + mp._ul(links)
    return mp._section("map", t["map"], body)


def short_page(mid: str, data: dict, lang: str) -> str:
    """HTML короткой страницы метода mid на языке lang."""
    entries = {m["id"]: m for m in data["methods"]}
    entry, ctx, esc = entries[mid], mp.Ctx(lang, {}, mp.Math()), html.escape
    names = {m: e["name"][lang] for m, e in entries.items()}
    back, ch = sp.page_path("methods", lang) + "#" + mid, mp.CHROME[lang]
    article = (mp.crumbs(entry, ctx) + f'  <h1>{esc(entry["name"][lang])}</h1>\n'
               f'  <p class="lead">{esc(TEXTS[lang]["soon"])}</p>\n'
               + what_section(mid, lang) + map_section(mid, ctx, names) + mp.sources_block(mid, entry, ctx)
               + f'  <p><a class="back" href="{back}">{esc(ch["to_list"])}</a></p>\n')
    body = (f'<div class="wrap">\n<article>\n{article}</article>\n</div>\n'
            f'<a class="to-list" href="{back}" aria-label="{esc(ch["to_list_aria"])}">↑</a>\n')
    page_t = {"title": f'{entry["name"][lang]} — BioStat',
              "description": tr(DESCRIPTIONS, next(m for m in CATALOG if m.method == mid).description, lang),
              "back": sp.PRIVACY[lang]["back"]}
    return sp.shell(f"methods/{mid}", page_t, lang, body, head=mp.CSS, header="", main_class="mp")


def pages(data: dict) -> dict:
    """Путь → HTML всех коротких страниц."""
    return {mp.page_file(f"methods/{mid}", lang): short_page(mid, data, lang) for mid, lang in short_pages()}
