/**
 * Разбор числа из поля ввода. Принимает запятую как десятичный разделитель
 * (ru/pt), промежуточные «0.», «.5», «-» не ломает: незаконченный ввод
 * возвращает null и остаётся в поле как текст, пока не станет числом.
 */
const NUMBER = /^[-+]?(\d+[.,]?\d*|[.,]\d+)([eE][-+]?\d+)?$/;

export function parseNumberText(text: string): number | null {
  const s = text.trim();
  if (!NUMBER.test(s)) return null;
  const v = Number(s.replace(",", "."));
  return Number.isFinite(v) ? v : null;
}

/** Число в единицах данных: digits знаков после точки, но малое (0.0004 моль/л) не превращается в ноль. */
export function fixedOrSmall(v: number, digits: number): string {
  return v !== 0 && Math.abs(v) < 10 ** (1 - digits) ? String(Number(v.toPrecision(3))) : v.toFixed(digits);
}

/** 20000 → «20 000»: в русском и португальском «20,000» читается как двадцать. Четыре цифры слитно — это и год. */
export function groupDigits(v: number): string {
  const text = String(Number(v.toPrecision(12)));
  if (Math.abs(v) < 10_000 || text.includes("e")) return text;
  const [whole, rest] = text.split(".");
  return whole.replace(/\B(?=(\d{3})+$)/g, "\u202f") + (rest ? `.${rest}` : "");
}

/** Нужно ли перезаписать текст поля новым внешним значением (не при наборе того же числа). */
export function needsSync(text: string, value: number | null | undefined): boolean {
  if (value === null || value === undefined) return text.trim() !== "" && parseNumberText(text) !== null;
  return parseNumberText(text) !== value;
}
