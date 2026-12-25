"""Детекция параметров CSV-файла перед парсингом.

Определяет кодировку, разделитель, десятичный знак и наличие заголовка.
Каждое решение сопровождается уверенностью — пользователь видит, что
распозналось, и может переопределить вручную.

Кодировка определяется через charset_normalizer: на кириллице в CP1251
он заметно надёжнее chardet (тот даёт уверенность ~0.2 на том же файле).
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from itertools import islice
from typing import Any

from charset_normalizer import from_bytes

from core.numtext import parse_cell, plain_number
from core.validation.messages import msg
from core.validation.types import is_missing

# Сколько байт читать для детекции — хватает и для больших файлов.
_SNIFF_BYTES = 64 * 1024
# Кандидаты в разделители в порядке приоритета при равенстве.
_DELIMITERS = ["\t", ";", "|", ","]
# Строк, по которым судим о разделителях, и доля одинаковых строк для уверенного выбора.
_LINES, _STABLE = 50, 0.8
_QUOTED = re.compile(r'"[^"]*"')
_COMMA_THOUSANDS = re.compile(r"[-+]?[1-9][0-9]{0,2}(?:,[0-9]{3})+")
# Минимум строк, чтобы судить о стабильности числа колонок.
_MIN_ROWS_FOR_STRUCTURE = 2


@dataclass
class DialectInfo:
    """Распознанные параметры файла с оценкой уверенности."""

    encoding: str
    encoding_confidence: float
    delimiter: str
    delimiter_confidence: float
    decimal: str
    has_header: bool
    n_columns: int
    notes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Сериализовать для передачи в интерфейс."""
        return {
            "encoding": self.encoding,
            "encoding_confidence": self.encoding_confidence,
            "delimiter": self.delimiter,
            "delimiter_confidence": self.delimiter_confidence,
            "decimal": self.decimal,
            "has_header": self.has_header,
            "n_columns": self.n_columns,
            "notes": self.notes,
        }


def detect_encoding(raw: bytes) -> tuple[str, float]:
    """Определить кодировку байтов.

    Возвращает имя кодировки и уверенность (0..1). При неудаче
    откатывается на UTF-8 с нулевой уверенностью.
    """
    if not raw:
        return "utf-8", 0.0
    if _is_utf8(raw[:_SNIFF_BYTES]):
        return ("utf-8-sig" if raw.startswith(_UTF8_BOM) else "utf-8"), 1.0

    match = from_bytes(raw[:_SNIFF_BYTES]).best()
    if match is None:
        return "utf-8", 0.0

    # charset_normalizer отдаёт chaos (0 = идеально) — переводим в уверенность.
    confidence = max(0.0, min(1.0, 1.0 - float(match.chaos)))
    return _canonical_encoding(match.encoding or "utf-8"), confidence


_UTF8_BOM = b"\xef\xbb\xbf"


def _is_utf8(sample: bytes) -> bool:
    """Байты — корректный UTF-8 (обрыв последнего символа на границе выборки допустим).

    Не-ASCII текст в другой кодировке почти никогда не бывает корректным UTF-8, а
    charset_normalizer на коротком UTF-8 ошибается: «да/нет» в 10 строк он
    принимает за корейскую johab с уверенностью 1.0.
    """
    for cut in range(4):  # до 3 байт незаконченного символа в конце выборки
        try:
            sample[:len(sample) - cut].decode("utf-8")
            return True
        except UnicodeDecodeError:
            if len(sample) - cut <= 0:
                return False
    return False


def _canonical_encoding(name: str) -> str:
    """Привести имя кодировки к общепринятому виду.

    charset_normalizer отдаёт имена вида ``utf_8``; пользователю и
    Python-кодекам привычнее ``utf-8``. ascii приводим к utf-8 как
    его подмножество.
    """
    normalized = name.strip().lower().replace("_", "-")
    aliases = {
        "ascii": "utf-8",
        "windows-1251": "cp1251",
        "utf-8-sig": "utf-8-sig",
    }
    return aliases.get(normalized, normalized)


def detect_delimiter(text: str) -> tuple[str, float]:
    """Определить разделитель колонок и уверенность (доля строк с самым частым числом вхождений).

    Запятая встречается и в числах («1,5»), и в заголовках («длина, мм»), поэтому табуляция, «;» и «|»,
    которых в заголовке столько же, сколько в строках, важнее её. Запятые в кавычках не считаются.
    """
    lines = _bare_lines(text)
    if not lines:
        return ",", 0.0
    if _one_decimal_column(lines) or _one_column_with_unit(lines):
        return "\t", 1.0

    best_delim, best_score, best_count = ",", 0.0, 1
    for delim in _DELIMITERS:
        counts = [ln.count(delim) for ln in lines]
        # Стабильность: доля строк с самым частым числом вхождений.
        mode = max(set(counts), key=counts.count)
        if mode == 0:
            continue
        score = counts.count(mode) / len(counts)
        if delim != "," and counts[0] == mode and score >= _STABLE:
            return delim, score
        # При равном счёте предпочитаем разделитель с большим числом колонок.
        if score > best_score or (score == best_score and mode > best_count):
            best_delim, best_score, best_count = delim, score, mode

    if best_score:
        return best_delim, best_score
    return ("\t" if "," in lines[0] else ","), 1.0  # одна колонка; запятая бывает только в заголовке «длина, мм»


def _bare_lines(text: str) -> list[str]:
    """Первые непустые строки без содержимого кавычек."""
    return [_QUOTED.sub("", ln) for ln in text.splitlines() if ln.strip()][:_LINES]


def _decimal_body(lines: list[str]) -> list[str]:
    """Строки под заголовком без пропусков, если все они — числа и есть «1,5»; иначе пусто."""
    body = [ln.strip() for ln in lines[1:] if not is_missing(ln)]
    decimals = (len(body) >= _MIN_ROWS_FOR_STRUCTURE and any("," in ln for ln in body)
                and all(parse_cell(ln, ",") is not None for ln in body))
    return body if decimals else []


def _one_decimal_column(lines: list[str]) -> bool:
    """Единственная колонка с десятичной запятой: заголовок без запятой, дальше только «1,5» и пропуски."""
    return "," not in lines[0] and bool(_decimal_body(lines))


def _one_column_with_unit(lines: list[str]) -> bool:
    """Единственная колонка «длина, мм» с числами «1,5» без кавычек.

    Две колонки целых выглядят почти так же («x, y», «3,10»). Их выдают запятая без пробела в заголовке
    и правые части разной длины с нулём на конце: дробь записали бы как «3,1» либо все дополнили бы нулями.
    """
    header, body = lines[0].strip() if lines else "", _decimal_body(lines)
    if not body or "," not in header or any(not part.startswith(" ") for part in header.split(",")[1:]):
        return False
    parts = [ln.split(",")[1] for ln in body if "," in ln]
    return len({len(p) for p in parts}) == 1 or not any(p.endswith("0") for p in parts)


def detect_decimal(text: str, delimiter: str) -> str:
    """Определить десятичный разделитель: точка или запятая.

    Признак — числа вида ``5,2`` в ячейках. Если запятая разделяет колонки, числа с ней стоят в кавычках
    («1,5» в выгрузке Google Sheets), а «1,234» там — скорее тысячи, чем дробь.
    """
    cells = _cells(text, delimiter)
    commas = [c for c in cells if _looks_numeric(c, ",")]
    dots = sum(_looks_numeric(c, ".") for c in cells if not _looks_numeric(c, ","))
    if delimiter == "," and all(_COMMA_THOUSANDS.fullmatch(c) for c in commas):
        return "."
    return "," if len(commas) > dots else "."


def _cells(text: str, delimiter: str) -> list[str]:
    """Ячейки первых строк; кавычки разобраны как в самом чтении файла."""
    rows = csv.reader(io.StringIO(text), delimiter=delimiter)
    return [cell.strip() for row in islice(rows, _LINES) for cell in row]


def _comma_note(text: str, delimiter: str) -> list[dict[str, Any]]:
    """Все числа с запятой вида «1,234»: дробь это или тысячи, по файлу не понять."""
    commas = [c for c in _cells(text, delimiter) if _looks_numeric(c, ",")]
    if not commas or not all(_COMMA_THOUSANDS.fullmatch(c) for c in commas):
        return []
    read = f"{parse_cell(commas[0], ','):g}"
    return [msg("comma_ambiguous", f"Запятая в числах прочитана как десятичная: {commas[0]} = {read}. Если это разделитель "
                "тысяч, убери её из файла", example=commas[0], read=read)]


def _one_column_note(text: str) -> list[dict[str, Any]]:
    """«длина, мм» и «1,5» прочитаны одной колонкой: догадка, о которой человек должен знать."""
    lines = _bare_lines(text)
    if not _one_column_with_unit(lines):
        return []
    name, example = lines[0].strip(), next(ln for ln in _decimal_body(lines) if "," in ln)
    read = f"{parse_cell(example, ','):g}"
    return [msg("one_column_comma", f"Файл прочитан как одна колонка «{name}», запятая в числах — десятичная: {example} = {read}. "
                "Если колонок две, раздели их точкой с запятой или табуляцией", name=name, example=example, read=read)]


def _looks_numeric(cell: str, decimal: str) -> bool:
    """Похожа ли ячейка на число с указанным десятичным знаком."""
    return decimal in cell and parse_cell(cell, decimal) is not None


def detect_header(text: str, delimiter: str) -> bool:
    """Есть ли строка заголовка.

    Эвристика: первая строка считается заголовком, если её ячейки
    нечисловые, а в следующих строках на тех же местах есть числа.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()][:20]
    if len(lines) < _MIN_ROWS_FOR_STRUCTURE:
        return True  # одна строка — безопаснее считать заголовком

    first, *rest = [[c.strip() for c in row] for row in csv.reader(lines, delimiter=delimiter)]
    if not first:
        return True

    first_numeric = sum(_is_number(c) for c in first)
    # Доля числовых ячеек в остальных строках на тех же позициях.
    body_numeric = 0
    body_total = 0
    for row in rest:
        for cell in row[: len(first)]:
            body_total += 1
            body_numeric += _is_number(cell)

    if body_total == 0:
        return True
    body_ratio = body_numeric / body_total
    first_ratio = first_numeric / len(first)
    # Заголовок: первая строка заметно менее числовая, чем тело.
    return first_ratio < body_ratio - 0.3 or first_numeric == 0


def _is_number(cell: str) -> bool:
    """Является ли ячейка числом (с точкой или запятой)."""
    return plain_number(cell) is not None


def detect_dialect(raw: bytes) -> DialectInfo:
    """Полная детекция параметров файла.

    Главная точка входа: принимает сырые байты файла, возвращает все
    распознанные параметры с уверенностью и замечаниями.
    """
    notes: list[dict[str, Any]] = []
    encoding, enc_conf = detect_encoding(raw)
    if enc_conf < 0.5:
        notes.append(
            msg("low_encoding_confidence",
                "Кодировка определена с низкой уверенностью — проверь предпросмотр")
        )

    try:
        text = raw[:_SNIFF_BYTES].decode(encoding, errors="replace")
    except LookupError:
        encoding, text = "utf-8", raw[:_SNIFF_BYTES].decode("utf-8", errors="replace")
        notes.append(msg("unknown_encoding_utf8",
                          "Неизвестная кодировка, использована UTF-8"))

    if "\ufffd" in text:
        notes.append(msg("unreadable_chars",
                          "В тексте есть нечитаемые символы — вероятно, кодировка неверна"))

    # NUL-байт проходит сквозь decode(errors="replace") как валидный
    # кодпоинт, но ломает csv.reader на Python < 3.13 (line contains NUL).
    # В нормальном тексте NUL не бывает — всегда артефакт битой кодировки.
    if "\x00" in text:
        text = text.replace("\x00", "")
        if not any(n.get("code") == "unreadable_chars" for n in notes):
            notes.append(msg("unreadable_chars",
                              "В тексте есть нечитаемые символы — вероятно, кодировка неверна"))

    delimiter, delim_conf = detect_delimiter(text)
    if delim_conf < 0.8:
        notes.append(msg("unstable_delimiter",
                          "Разделитель нестабилен по строкам — проверь предпросмотр"))

    decimal = detect_decimal(text, delimiter)
    if decimal == ",":
        notes.extend(_one_column_note(text) or _comma_note(text, delimiter))
    has_header = detect_header(text, delimiter)
    n_columns = _count_columns(text, delimiter)

    return DialectInfo(
        encoding=encoding,
        encoding_confidence=enc_conf,
        delimiter=delimiter,
        delimiter_confidence=delim_conf,
        decimal=decimal,
        has_header=has_header,
        n_columns=n_columns,
        notes=notes,
    )


def _count_columns(text: str, delimiter: str) -> int:
    """Наиболее частое число колонок по первым строкам."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    counts = []
    for i, row in enumerate(reader):
        if i >= 50:
            break
        if row:
            counts.append(len(row))
    if not counts:
        return 0
    return max(set(counts), key=counts.count)
