/** Обезвреживание текста из файла пользователя перед вставкой в HTML и в CSV (аудит 03-01, 03-04). */

const HTML_ENTITIES: Record<string, string> = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

/**
 * Текст для подсказки графика. ECharts вставляет строку из `tooltip.formatter`
 * как HTML, поэтому метка группы вида `<img onerror=…>` исполнялась бы как код.
 */
export function escapeHtml(text: unknown): string {
  return String(text ?? "").replace(/[&<>"']/g, (ch) => HTML_ENTITIES[ch]);
}

/** Начало ячейки, которое Excel читает как формулу (OWASP, CSV Injection). */
const FORMULA_START = /^[=+\-@\t\r]/;

/**
 * Файл CSV для Excel на языке интерфейса. Русский и португальский Excel ждут «;» и десятичную запятую: точку они
 * читают как дату («4.5» → 4 мая) или разделитель тысяч («1.234» → 1234). Английский ждёт запятую и точку.
 * BOM — чтобы Excel узнал UTF-8.
 */
export function csvFile(rows: (string | number)[][], lang: string): string {
  const [delimiter, decimal] = lang === "en" ? [",", "."] : [";", ","];
  return "\ufeff" + rows.map((r) => r.map((x) => csvCell(x, delimiter, decimal)).join(delimiter)).join("\n") + "\n";
}

/**
 * Ячейка CSV. Строка, начинающаяся с `=`, `+`, `-`, `@`, табуляции или возврата
 * каретки, получает впереди апостроф — Excel покажет её текстом, а не выполнит.
 * Числа (в том числе отрицательные) не трогаются.
 */
export function csvCell(value: string | number, delimiter = ";", decimal = "."): string {
  if (typeof value === "number") return String(value).replace(".", decimal);
  const text = FORMULA_START.test(value) ? `'${value}` : value;
  return text.includes('"') || text.includes(delimiter) || /[,\n\r]/.test(text)
    ? `"${text.replace(/"/g, '""')}"`
    : text;
}
