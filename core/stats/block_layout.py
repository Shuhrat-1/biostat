"""Раскладка «блок × вариант»: ANOVA с блоками (RCBD) или смешанная модель.

RCBD требует ровно одного наблюдения каждого варианта в каждом блоке. Погибшая делянка, несколько
измерений на делянке или второй фактор в файле это нарушают; тогда та же структура описывается
смешанной моделью (REML, Welham, гл. 16) [карта: B1.9]: вариант фиксирован, блок случаен, а если в ячейке
несколько строк — ещё и «блок.вариант», чтобы строки одной ячейки не считались повторностями.
При полной раскладке F совпадает с ANOVA с блоками (в том числе по средним ячеек).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from core.validation.types import is_missing, parse_number


@dataclass(frozen=True)
class BlockLayout:
    """Число строк с откликом в ячейках (блок, вариант)."""

    cells: Counter
    blocks: int
    groups: int

    @property
    def empty(self) -> int:
        return self.blocks * self.groups - len(self.cells)

    @property
    def most(self) -> int:
        return max(self.cells.values(), default=0)

    @property
    def complete(self) -> bool:
        return self.empty == 0 and self.most == 1

    @property
    def shared(self) -> bool:
        """Хотя бы в одном блоке встречаются разные варианты."""
        return len(self.cells) > len({b for b, _ in self.cells})


def block_layout(table: Any, value: str, group: str, block: str) -> BlockLayout:
    """Ячейки по строкам, где есть отклик, вариант и блок."""
    decimal = table.dialect.decimal
    rows = [(b.strip(), g.strip()) for v, g, b in zip(*(table.column_values(c) for c in (value, group, block)))
            if not any(is_missing(x) for x in (v, g, b)) and parse_number(v, decimal) is not None]
    every = [(b.strip(), g.strip()) for g, b in zip(table.column_values(group), table.column_values(block))
             if not is_missing(g) and not is_missing(b)]
    return BlockLayout(Counter(rows), len({b for b, _ in every}), len({g for _, g in every}))


def mixed_columns(layout: BlockLayout, value: str, group: str, block: str) -> dict[str, str]:
    """Роли смешанной модели для этой раскладки."""
    inner = {"stratum_2": group} if layout.most > 1 and layout.shared else {}
    return {"value": value, "factor_a": group, "stratum_1": block, **inner}
