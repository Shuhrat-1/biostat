import { translateCoreError, type ErrorLang } from "./coreErrors";
import { errorKey, explainError } from "./userErrors";

/** Текст любой ошибки на языке интерфейса: известный сбой загрузки, отказ ядра или исходное сообщение. */
export function errorText(error: unknown, t: (key: string) => string, lang: ErrorLang): string {
  const message = error instanceof Error ? error.message : String(error);
  return errorKey(message) ? explainError(error, t) : translateCoreError(message, lang);
}
