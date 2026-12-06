/**
 * Слияние правил итога (этап «Что дальше») с сигналами по данным.
 *
 * Правило итога может заменять предупреждение «до запуска» о том же
 * (`supersedes`: O.6 «φ уже оценён, дальше …» → G.1 «оцените φ»):
 * после расчёта карта показывает одно, а не оба. Только чистые функции.
 */

import type { FiredSignal } from "./pyodide/bridge";

/** Сигналы по данным без заменённых итогом, затем сигналы итога. */
export function mergeOutcome(fired: FiredSignal[], outcome: FiredSignal[]): FiredSignal[] {
  const replaced = new Set(outcome.flatMap((sig) => sig.supersedes ?? []));
  return [...fired.filter((sig) => !replaced.has(sig.id)), ...outcome];
}
