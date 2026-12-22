"""Классические наборы «время до события» (копии опубликованных данных).

GEHAN — ремиссия при остром лейкозе, недели: 6-меркаптопурин против плацебо, по 21 больному
(Freireich et al. 1963; Gehan 1965; в R — MASS::gehan). AML — выживаемость при остром миелолейкозе,
поддерживающая терапия или нет (Miller 1981; в R — survival::aml). Пара (время, 1 — событие, 0 — цензура).
"""

SIX_MP = [(6, 1), (6, 1), (6, 1), (7, 1), (10, 1), (13, 1), (16, 1), (22, 1), (23, 1), (6, 0), (9, 0), (10, 0),
          (11, 0), (17, 0), (19, 0), (20, 0), (25, 0), (32, 0), (32, 0), (34, 0), (35, 0)]
PLACEBO = [(t, 1) for t in (1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23)]
AML_MAINTAINED = [(9, 1), (13, 1), (13, 0), (18, 1), (23, 1), (28, 0), (31, 1), (34, 1), (45, 0), (48, 1), (161, 0)]
AML_NOT = [(5, 1), (5, 1), (8, 1), (8, 1), (12, 1), (16, 0), (23, 1), (27, 1), (30, 1), (33, 1), (43, 1), (45, 1)]


def gehan_columns() -> dict[str, list]:
    rows = [("6-MP", *r) for r in sorted(SIX_MP, key=lambda r: (r[0], -r[1]))] + [("плацебо", *r) for r in PLACEBO]
    return {"группа": [r[0] for r in rows], "недели": [r[1] for r in rows], "событие": [r[2] for r in rows]}


def aml_columns() -> dict[str, list]:
    rows = [("maintained", *r) for r in AML_MAINTAINED] + [("nonmaintained", *r) for r in AML_NOT]
    return {"arm": [r[0] for r in rows], "time": [r[1] for r in rows], "status": [r[2] for r in rows]}
