/** Тексты с подстановкой: «{k} из {m} пар» — и числа в них. */

import { useT } from "./i18n";

export type Tf = (key: string, params?: Record<string, unknown>) => string;

export function useTf(): Tf {
  const t = useT();
  return (key, params = {}) => t(key).replace(/\{(\w+)\}/g, (_, k) => fmtValue(params[k]));
}

export function fmtValue(v: unknown): string {
  if (typeof v !== "number") return v == null ? "—" : String(v);
  if (Number.isInteger(v)) return String(v);
  return Math.abs(v) >= 100 ? v.toFixed(1) : String(Number(v.toPrecision(4)));
}
