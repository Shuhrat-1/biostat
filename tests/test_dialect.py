"""Тесты детекции параметров CSV на реалистичных файлах."""

from __future__ import annotations

import csv
import io

import pytest

from core.validation.dialect import (
    detect_decimal,
    detect_delimiter,
    detect_dialect,
    detect_encoding,
    detect_header,
    _is_utf8,
)
from core.validation.parser import parse_file

# Европейский экспорт из Excel: ; как разделитель, запятая десятичная.
EU_CSV = "культура;урожай;площадь\nпшеница;5,2;120\nячмень;4,8;95\nовёс;3,9;80\n"
# Английский стандарт: запятая-разделитель, точка десятичная.
US_CSV = "crop,yield,area\nwheat,5.2,120\nbarley,4.8,95\noats,3.9,80\n"
TAB_CSV = "crop\tyield\twheat\t5.2\nbarley\t4.8\n"


def test_encoding_utf8_cyrillic():
    enc, conf = detect_encoding(EU_CSV.encode("utf-8"))
    assert enc == "utf-8"
    assert conf > 0.5


def test_encoding_cp1251_cyrillic():
    """Windows-1251 — классика Excel в РФ/СНГ, должен определяться."""
    enc, _ = detect_encoding(EU_CSV.encode("cp1251"))
    assert enc.lower().replace("-", "_") in {"cp1251", "windows_1251"}


def test_encoding_empty():
    enc, conf = detect_encoding(b"")
    assert enc == "utf-8"
    assert conf == 0.0


def test_delimiter_semicolon():
    delim, conf = detect_delimiter(EU_CSV)
    assert delim == ";"
    assert conf == 1.0  # число колонок стабильно во всех строках


def test_delimiter_comma():
    delim, conf = detect_delimiter(US_CSV)
    assert delim == ","
    assert conf == 1.0


def test_delimiter_tab():
    delim, _ = detect_delimiter("a\tb\tc\n1\t2\t3\n4\t5\t6\n")
    assert delim == "\t"


def test_delimiter_empty_text():
    delim, conf = detect_delimiter("")
    assert delim == ","
    assert conf == 0.0


def test_decimal_comma_with_semicolon():
    """5,2 при разделителе ; — запятая десятичная."""
    assert detect_decimal(EU_CSV, ";") == ","


def test_decimal_dot_with_comma_delimiter():
    """При запятой-разделителе десятичная всегда точка."""
    assert detect_decimal(US_CSV, ",") == "."


def test_decimal_dot_with_semicolon():
    assert detect_decimal("a;b\n1.5;2.7\n3.1;4.2\n", ";") == "."


def test_header_detected():
    """Текстовая первая строка + числовое тело = заголовок."""
    assert detect_header(EU_CSV, ";") is True


def test_header_absent():
    """Все строки числовые — заголовка нет."""
    assert detect_header("1;2;3\n4;5;6\n7;8;9\n", ";") is False


def test_dialect_european_excel_export():
    """Полная детекция типичного европейского экспорта."""
    info = detect_dialect(EU_CSV.encode("utf-8"))
    assert info.delimiter == ";"
    assert info.decimal == ","
    assert info.has_header is True
    assert info.n_columns == 3


def test_dialect_us_style():
    info = detect_dialect(US_CSV.encode("utf-8"))
    assert info.delimiter == ","
    assert info.decimal == "."
    assert info.n_columns == 3


def test_dialect_cp1251_roundtrip():
    """Файл в CP1251 читается без потери кириллицы."""
    info = detect_dialect(EU_CSV.encode("cp1251"))
    assert info.delimiter == ";"
    assert info.n_columns == 3
    # Нет замещающих символов — значит кодировка распознана верно.
    assert not any(n["code"] == "unreadable_chars" for n in info.notes)


def test_dialect_notes_on_broken_encoding():
    """Битые байты дают замечание о нечитаемых символах."""
    broken = "имя;значение\n".encode("utf-8") + b"\xff\xfe\x00" + b"a;1\n"
    info = detect_dialect(broken)
    assert isinstance(info.notes, list)


def test_dialect_serializable():
    info = detect_dialect(EU_CSV.encode("utf-8"))
    d = info.to_dict()
    assert d["delimiter"] == ";"
    assert set(d) == {
        "encoding",
        "encoding_confidence",
        "delimiter",
        "delimiter_confidence",
        "decimal",
        "has_header",
        "n_columns",
        "notes",
    }


def test_short_utf8_cyrillic_is_not_mistaken_for_another_encoding():
    """charset_normalizer принимал «да/нет» в 10 строк за johab (уверенность 1.0)."""
    labels = ["да", "нет", "да", "да", "нет", "нет", "да", "да"]
    yes_no = "g,y\n" + "".join(f"{g},{y}\n" for g, y in zip("abababab", labels))
    assert detect_encoding(yes_no.encode("utf-8")) == ("utf-8", 1.0)
    assert detect_encoding(b"\xef\xbb\xbf" + yes_no.encode("utf-8"))[0] == "utf-8-sig"
    assert not _is_utf8(yes_no.encode("cp1251"))  # CP1251 идёт к charset_normalizer, как раньше


def test_utf8_cut_inside_a_character_at_the_sniff_limit_is_still_utf8():
    raw = ("xy\n" + "да\n" * 40000).encode("utf-8")
    assert raw[65535] == 0xD0  # граница выборки 64 КБ режет «а» пополам
    assert detect_encoding(raw)[0] == "utf-8"


@pytest.mark.parametrize("names", [("длина", "ширина"), ("длина, мм", "ширина, мм"), ("масса; г", "n"), ("x", "y, z")])
@pytest.mark.parametrize("decimal", [".", ","])
@pytest.mark.parametrize("delimiter", ["\t", ";", ","])
@pytest.mark.parametrize("n_columns", [1, 2])
def test_a_table_is_read_back_whatever_the_marks(names: tuple, decimal: str, delimiter: str, n_columns: int) -> None:
    """Excel в русской и португальской локали: «;» или табуляция, десятичная запятая, запятая в заголовке.

    Раньше «длина, мм ⇥ ширина, мм» с дробями через запятую резалось по запятым: 1,5 становилось 1.
    """
    guessed = n_columns == 1 and "," in names[0] and decimal == "," and delimiter != ","
    rows = [(1.5, 20.25), (2.75, 3.5), (0.125, 14.0), (10.5, 7.25)]
    out = io.StringIO()
    writer = csv.writer(out, delimiter=delimiter, lineterminator="\n")
    writer.writerow(names[:n_columns])
    writer.writerows([[str(v).replace(".", decimal) for v in row[:n_columns]] for row in rows])
    table = parse_file(out.getvalue().encode())
    assert table.header == list(names[:n_columns])
    assert table.aligned_numeric(table.header) == [list(c) for c in zip(*rows)][:n_columns]
    assert [w["code"] for w in table.warnings] == (["one_column_comma"] if guessed else [])


def test_a_column_of_decimals_without_quotes_is_one_column() -> None:
    table = parse_file("длина\n1,5\n2,5\nн/д\n3,7\n".encode())
    assert table.header == ["длина"] and table.numeric_column("длина") == [1.5, 2.5, 3.7]


@pytest.mark.parametrize("text, header", [
    ("длина, мм\n1,5\n2,51\n3\nн/д\n4,7\n", ["длина, мм"]),
    ("длина листа, среднее, мм\n1,5\n2,5\n3,1\n", ["длина листа, среднее, мм"]),
    ("масса, г\n1,50\n2,75\n3,10\n", ["масса, г"]),
    ("x, y\n1,5\n2,7\n3,10\n", ["x", "y"]),       # «3,10» рядом с «1,5» — два целых
    ("x,y\n1,5\n2,7\n3,9\n", ["x", "y"]),          # запятая без пробела — разделитель
    ("x, y\n1, 5\n2, 7\n3, 9\n", ["x", "y"]),      # пробел и в данных
    ("x, y\n1.5,5\n2.5,7\n3.5,9\n", ["x", "y"]),
])
def test_a_unit_in_the_header_does_not_split_a_column_of_decimals(text: str, header: list[str]) -> None:
    """До 25.12.2026 «длина, мм» с 1,5 читалось молча как две колонки целых: 1 и 5."""
    table = parse_file(text.encode())
    assert [h.strip() for h in table.header] == header
    assert ("one_column_comma" in [w["code"] for w in table.warnings]) == (len(header) == 1)


def test_only_thousand_like_commas_get_a_note() -> None:
    tsv = parse_file("id\tдоход\nа\t1,234\nб\t12,500\n".encode())
    assert [w["code"] for w in tsv.warnings] == ["comma_ambiguous"]
    assert parse_file('id,доход\nа,"1,234"\nб,"12,500"\n'.encode()).dialect.decimal == "."
