import { useEffect, useState, type CSSProperties } from "react";
import { needsSync, parseNumberText } from "./numberText";

/**
 * Числовое поле с текстовым состоянием. У `<input type="number">` с value из
 * числа набор «0.0» превращался в «0» и точка пропадала: число 0.0 = 0.
 * Здесь текст хранится как набран, наверх уходит только готовое число.
 */
export function NumberField({ id, value, onChange, style, allowEmpty = false, label }: {
  id?: string;
  value: number | null | undefined;
  onChange: (v: number | null) => void;
  style?: CSSProperties;
  allowEmpty?: boolean;
  label?: string;
}) {
  const [text, setText] = useState(value === null || value === undefined ? "" : String(value));
  useEffect(() => {
    if (needsSync(text, value)) setText(value === null || value === undefined ? "" : String(value));
    // текст намеренно не в зависимостях: синхронизация только при внешней смене числа
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);
  const invalid = text.trim() !== "" && parseNumberText(text) === null;
  return (
    <input id={id} type="text" inputMode="decimal" autoComplete="off" aria-label={label}
      aria-invalid={invalid || undefined} style={style} value={text}
      onChange={(e) => {
        const raw = e.target.value;
        setText(raw);
        const v = parseNumberText(raw);
        if (v !== null) onChange(v);
        else if (raw.trim() === "" && allowEmpty) onChange(null);
      }} />
  );
}
