/**
 * План анализа (этап 1): цель, α, направление H₁, вид сравнений, наименьшая
 * важная разность d. Хранится как журнал — в памяти вкладки и в выгрузке.
 *
 * План ничего не навязывает: даёт подсказки в формы, отмечает отклонения в
 * журнале и сравнивает разности с d (Welham, стр. 84, 201, 253). Только чистые
 * функции — их тестирует Node (tests/test_plan.py).
 */

export type Direction = "two-sided" | "greater" | "less";
export type Comparisons = "all" | "control" | "planned" | "trend" | "none";
export type Goal = "difference" | "equivalence";

export interface Plan {
  question: string;
  response: string;
  factor: string;
  alpha: number;
  /** Направление H₁ относительно контроля: «больше контроля» = greater. */
  direction: Direction;
  comparisons: Comparisons;
  control: string;
  /** Наименьшая важная разность в единицах отклика; null — не задана. */
  d: number | null;
  goal: Goal;
}

export const EMPTY_PLAN: Plan = {
  question: "", response: "", factor: "", alpha: 0.05, direction: "two-sided",
  comparisons: "all", control: "", d: null, goal: "difference",
};

/** Процедура mean_comparisons для вида сравнений плана (Welham, стр. 201). */
const PROCEDURE: Partial<Record<Comparisons, string>> = { all: "tukey", control: "dunnett", planned: "holm" };

/** Вид сравнений, который выполняет прогон; null — прогон не про сравнения. */
export function comparisonKind(method: string, params: Record<string, unknown>): Comparisons | null {
  if (method === "tukey_hsd" || method === "scheffe_test") return "all";
  if (method === "polynomial_contrasts") return "trend";
  if (method === "treatment_contrasts") return "planned";
  if (method !== "mean_comparisons") return null;
  const procedure = String(params.procedure ?? "tukey");
  if (procedure === "tukey" || procedure === "alsd" || procedure === "scott_knott") return "all";
  return procedure === "dunnett" ? "control" : "planned";
}

/**
 * Значения формы из плана: α, сторона H₁ (только где ясно, что это «вариант −
 * контроль»), процедура и контроль сравнений, граница эквивалентности и δ
 * повторности = d. ``names`` — параметры открытого метода.
 */
export function planValues(plan: Plan, method: string, names: string[]): Record<string, string> {
  const out: Record<string, string> = {};
  const has = (name: string) => names.includes(name);
  if (has("alpha")) out.alpha = String(plan.alpha);
  if (has("alternative") && (plan.direction === "two-sided" || method === "mean_comparisons")) {
    out.alternative = plan.direction;
  }
  if (method === "mean_comparisons" && PROCEDURE[plan.comparisons]) {
    out.procedure = PROCEDURE[plan.comparisons] as string;
  }
  if (has("control") && plan.control) out.control = plan.control;
  if (plan.d !== null && plan.d > 0) {
    if (method === "equivalence_test") out.margin = String(plan.d);
    if (["replication_power", "replication_plan", "split_plot_plan"].includes(method)) out.delta = String(plan.d);
  }
  return out;
}

export type Deviation = "alpha" | "alternative" | "comparisons";

/** Отклонения прогона от плана; пусто — по плану. Отклонение не запрет, а запись. */
export function deviations(plan: Plan, method: string, params: Record<string, unknown>): Deviation[] {
  const out: Deviation[] = [];
  if (typeof params.alpha === "number" && Math.abs(params.alpha - plan.alpha) > 1e-12) out.push("alpha");
  if (typeof params.alternative === "string") {
    const sided = params.alternative !== "two-sided";
    const planned = plan.direction !== "two-sided";
    const wrongSide = method === "mean_comparisons" && sided && params.alternative !== plan.direction;
    if (sided !== planned || wrongSide) out.push("alternative");
  }
  const kind = comparisonKind(method, params);
  if (kind !== null && kind !== plan.comparisons) out.push("comparisons");
  return out;
}

export type Practical = "small" | "important" | "unclear" | "not_excluded" | "within";

/**
 * Разность с ДИ против наименьшей важной разности d (Welham, стр. 84, 253):
 * значимо и весь ДИ внутри (−d, d) — «мало»; значимо и весь ДИ за d — «важно»;
 * значимо, но ДИ задевает d — «неясно»; не значимо и ДИ задевает ±d — «не
 * исключено»; не значимо и ДИ внутри (−d, d) — «практически равны» (95-% ДИ
 * строже 90-% у TOST).
 */
export function practical(d: number, lower: number, upper: number): Practical {
  const significant = lower > 0 || upper < 0;
  const inside = lower > -d && upper < d;
  if (!significant) return inside ? "within" : "not_excluded";
  if (inside) return "small";
  return Math.min(Math.abs(lower), Math.abs(upper)) >= d ? "important" : "unclear";
}

export interface Difference {
  label: string;
  diff: number;
  lower: number;
  upper: number;
}

const finite = (...xs: unknown[]) => xs.every((x) => typeof x === "number" && Number.isFinite(x));

/**
 * Разности с ДИ в единицах отклика из результата: сравнения после ANOVA
 * (вторая − первая группа) и t-тесты. Регрессия и GLM — позже: одной разности нет.
 */
export function differences(result: { method: string; statistics: Record<string, unknown>;
  parameters: Record<string, unknown> }): Difference[] {
  const rows = result.parameters.comparisons;
  if (Array.isArray(rows)) {
    return rows.filter((r) => finite(r.mean_diff, r.ci_lower, r.ci_upper)).map((r) => ({
      label: `${r.group2} − ${r.group1}`, diff: r.mean_diff, lower: r.ci_lower, upper: r.ci_upper }));
  }
  const st = result.statistics;
  if (!["two_sample_t", "paired_t", "one_sample_t"].includes(result.method)) return [];
  if (!finite(st.mean_diff, st.ci_lower, st.ci_upper)) return [];
  return [{ label: "", diff: st.mean_diff as number, lower: st.ci_lower as number,
    upper: st.ci_upper as number }];
}
