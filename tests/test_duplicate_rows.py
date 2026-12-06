"""Заметка о полностью совпадающих строках (шаг C плана последовательности анализа).

Номера — строки файла, как в Excel (заголовок — 1, пустые строки считаются).
Выбросы и повторы не удаляются: решение — по первичным записям (Welham, стр. 109).
"""

from __future__ import annotations

from core.validation.parser import parse_file


def _codes(text: str) -> dict[str, dict]:
    return {w["code"]: w for w in parse_file(text.encode()).warnings}


def test_identical_measurement_rows_are_reported_with_excel_rows() -> None:
    text = "сорт,урожай\nA,4.11\nB,5.32\n\nA,4.11\nC,6.05\nB,5.32\nA,4.11\n"
    note = _codes(text)["duplicate_rows"]
    assert note["params"] == {"n": 3, "rows": "2 = 5 = 8; 3 = 7"}


def test_trailing_empty_cells_do_not_hide_a_repeat() -> None:
    text = "x,y,z\n1.5,2.7,\n1.5,2.7\n3.1,4.2,5\n"
    assert _codes(text)["duplicate_rows"]["params"]["rows"] == "2 = 3"


def test_raw_categorical_observations_repeat_normally() -> None:
    """Сырые наблюдения из меток и мелких счётов: совпадения — норма, заметки нет."""
    text = "пол,цвет,число\n" + "м,рыжий,1\nж,чёрный,2\n" * 10
    assert "duplicate_rows" not in _codes(text)


def test_no_note_without_repeats() -> None:
    assert "duplicate_rows" not in _codes("x,y\n1.1,2\n1.2,3\n1.3,4\n")
