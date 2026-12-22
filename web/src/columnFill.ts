/**
 * Подстановка колонок в форму метода по клику на лист карты
 * (decision-tree-spec v2, раздел 10, этап 3).
 *
 * Источник — роли, которые карта уже знает: колонки, выбранные в формах
 * других методов, плюс колонка-кандидат в блоки, найденная по имени (B1.1).
 * Слоты разных методов называются по-разному (value / y, group / factor_a),
 * поэтому роли сопоставляются по семействам.
 */

import families from "./roleFamilies.json";
import type { ColumnSelection, FiredSignal, MethodSuggestion } from "./pyodide/bridge";

type Slot = keyof ColumnSelection;

/**
 * Слоты одного смысла: отклик и основной фактор в разных методах. Таблица
 * общая с ядром (core/validation/recognize.py, состав сверяет pytest).
 */
const FAMILIES: Slot[][] = [families.response as Slot[], families.factor as Slot[]];

/**
 * Слоты, роль которых действует, только пока слот есть в форме текущего
 * метода: по наличию x ядро выбирает модель для диагностики (регрессия
 * или модель вариантов).
 */
export const ACTIVE_ONLY = families.activeOnly as Slot[];

/** Слоты, из которых можно взять колонку для данного (сначала — тот же). */
export function equivalents(slot: Slot): Slot[] {
  const family = FAMILIES.find((f) => f.includes(slot));
  return family ? [slot, ...family.filter((s) => s !== slot)] : [slot];
}

/**
 * Колонка, похожая на блоки по имени (B1.1), — только если такая одна:
 * из двух кандидатов форма не выбирает (аудит 05-10).
 */
export function blockCandidate(fired: FiredSignal[]): string | undefined {
  const params = fired.find((f) => f.id === "B1.1")?.message.params;
  const n = params?.n;
  return typeof params?.c === "string" && (n === undefined || n === 1) ? params.c : undefined;
}

/** Колонка события, распознанная по имени (сигнал R2.15). */
export function eventCandidate(fired: FiredSignal[]): string | undefined {
  const e = fired.find((f) => f.id === "R2.15")?.message.params?.e;
  return typeof e === "string" ? e : undefined;
}

/** Колонка времени из сигнала серийной корреляции (DIAG.2). */
export function timeCandidate(fired: FiredSignal[]): string | undefined {
  const time = fired.find((f) => f.id === "DIAG.2")?.message.params?.t;
  return typeof time === "string" ? time : undefined;
}

/** Роли карты + блок, время и колонка события, распознанные по имени (если этих ролей нет). */
export function knownRoles(roles: ColumnSelection, fired: FiredSignal[]): ColumnSelection {
  const block = roles.block ?? blockCandidate(fired);
  const event = roles.event ?? eventCandidate(fired);
  const time = roles.time ?? timeCandidate(fired);
  return { ...roles, ...(block ? { block } : {}), ...(event ? { event } : {}), ...(time ? { time } : {}) };
}

/**
 * Колонка блоков при выборе метода карточкой (аудит 05-10): лист карты её
 * подставлял, карточка — нет. Подставляем, если слот пуст, колонка-кандидат
 * одна, подходит слоту и не занята другим слотом.
 */
export function fillBlock(
  columns: ColumnSelection,
  spec: MethodSuggestion | undefined,
  block: string | undefined,
): { columns: ColumnSelection; filled: Slot[] } {
  const fits = block && spec?.needs.block?.includes(block) && !columns.block
    && !Object.values(columns).includes(block);
  return fits ? { columns: { ...columns, block }, filled: ["block"] } : { columns, filled: [] };
}

/**
 * Колонки для нового метода. Уже выбранные и подходящие слоты не трогаем;
 * пустые заполняем из ролей, если колонка подходит слоту по типу и ещё не
 * занята другим слотом. Возвращает колонки и список подставленных слотов.
 */
export function fillColumns(
  current: ColumnSelection,
  roles: ColumnSelection,
  spec: MethodSuggestion,
): { columns: ColumnSelection; filled: Slot[] } {
  const columns: ColumnSelection = {};
  for (const slot of Object.keys(spec.needs) as Slot[]) {
    const name = current[slot];
    if (name && spec.needs[slot].includes(name)) columns[slot] = name;
  }
  const filled: Slot[] = [];
  for (const slot of Object.keys(spec.needs) as Slot[]) {
    if (columns[slot]) continue;
    const used = new Set(Object.values(columns));
    const pick = equivalents(slot)
      .map((s) => roles[s])
      .find((name): name is string => Boolean(name) && spec.needs[slot].includes(name!) && !used.has(name!));
    if (pick) {
      columns[slot] = pick;
      filled.push(slot);
    }
  }
  return { columns, filled };
}
