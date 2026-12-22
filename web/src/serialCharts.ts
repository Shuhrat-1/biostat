/**
 * Регрессия с автокорреляцией AR(1) (core/stats/serial.py): ряд с линией модели и автокорреляция
 * остатков — обычной регрессии и после учёта ρ.
 */
import type * as echarts from "echarts/core";
import { escapeHtml as esc } from "./escape";
import type { PlotBundle } from "./pyodide/bridge";
import { chart, seriesStyle } from "./styles";

type T = (key: string) => string;
export type Serial = NonNullable<PlotBundle["serial"]>;

const EPOCH = 719163; // 1970-01-01 в днях от 0001-01-01 (date.toordinal)
const short = (v: number) => String(Number(v.toPrecision(4)));
const axis = { axisLabel: { color: chart.axis }, nameTextStyle: { color: chart.axis },
  axisLine: { lineStyle: { color: chart.axisLine } }, splitLine: { lineStyle: { color: chart.grid } } };

/** Подпись момента: дни и месяцы — датой, остальное — числом. */
export function timeLabel(v: number, unit: Serial["time_unit"]): string {
  if (unit === "day") return new Date((Math.round(v) - EPOCH) * 864e5).toISOString().slice(0, 10);
  if (unit === "month") {
    const m = Math.round(v) - 1;
    return `${Math.floor(m / 12)}-${String((m % 12) + 1).padStart(2, "0")}`;
  }
  return unit === "number" ? short(v) : String(Math.round(v * 100) / 100);
}

function lineOption(p: Serial, t: T): echarts.EChartsCoreOption {
  const single = p.series.length === 1;
  const label = (v: number) => timeLabel(v, p.time_unit);
  return {
    animation: false,
    legend: { show: !single, type: "scroll", top: 0, textStyle: { color: chart.axis }, data: p.series.map((s) => s.name) },
    grid: { left: 16, right: 24, top: single ? 34 : 60, bottom: 44, containLabel: true },
    tooltip: { trigger: "item", formatter: (q: any) => `${single ? "" : `<b>${esc(q.seriesName)}</b><br/>`}${esc(label(q.value[0]))}: ${short(q.value[1])}` },
    xAxis: { type: "value", scale: true, name: p.time_name || t("plots.serial.row"), nameLocation: "middle", nameGap: 28, ...axis,
      splitLine: { show: false }, minInterval: p.time_unit === "number" ? 0 : 1,
      axisLabel: { color: chart.axis, hideOverlap: true, formatter: label } },
    yAxis: { type: "value", scale: true, name: p.value_name, ...axis, axisLine: { onZero: false, lineStyle: { color: chart.axisLine } } },
    series: p.series.flatMap((s, i) => {
      const { color } = seriesStyle(i);
      return [
        { name: s.name, type: "line", z: 3, symbol: "circle", symbolSize: 6, data: s.points.map((r) => [r[0], r[1]]),
          itemStyle: { color }, lineStyle: { color, width: 1, opacity: 0.55 } },
        { name: s.name, type: "line", z: 4, silent: true, showSymbol: false, data: s.points.map((r) => [r[0], r[2]]),
          itemStyle: { color }, lineStyle: { color: single ? chart.fit : color, width: 2.4 } },
      ];
    }),
  };
}

function acfOption(p: Serial, t: T): echarts.EChartsCoreOption {
  const { lags, before, after, limit } = p.acf;
  const bar = (name: string, data: number[], color: string) => ({ name, type: "bar", data, barMaxWidth: 12, itemStyle: { color } });
  const line = { silent: true, symbol: "none", label: { show: false }, lineStyle: { color: chart.ref, type: "dashed", width: 1 },
    data: [{ yAxis: limit }, { yAxis: -limit }] };
  const top = Math.max(limit, ...before.map(Math.abs), ...after.map(Math.abs));
  const edge = Math.min(1, Math.ceil(top * 5 + 0.25) / 5);
  return {
    animation: false,
    legend: { top: 0, textStyle: { color: chart.axis } },
    grid: { left: 16, right: 16, top: 34, bottom: 44, containLabel: true },
    tooltip: { trigger: "axis", valueFormatter: (v: any) => Number(v).toFixed(3) },
    xAxis: { type: "category", data: lags.map(String), name: t("plots.serial.lag"), nameLocation: "middle", nameGap: 28, ...axis,
      axisLine: { onZero: true, lineStyle: { color: chart.axisLine } }, axisLabel: { color: chart.axis, hideOverlap: true },
      axisTick: { show: false }, offset: 0, position: "bottom" },
    yAxis: { type: "value", min: -edge, max: edge, ...axis },
    series: [{ ...bar(t("plots.serial.before"), before, chart.axisLine), markLine: line }, bar(t("plots.serial.after"), after, seriesStyle(0).color)],
  };
}

export function serialItems(p: Serial, t: T) {
  return [
    { key: "serial_line", title: t("plots.serial_line"), option: lineOption(p, t), height: p.series.length > 1 ? 380 : 340 },
    { key: "serial_acf", title: t("plots.serial_acf"), option: acfOption(p, t), height: 300 },
  ];
}

/** Сводка для диктора. */
export function serialSummary(key: string, p: Serial, t: T): string {
  if (key === "serial_acf") {
    return `${t("plots.serial.lag")} 1: ${t("plots.serial.before")} ${p.acf.before[0].toFixed(2)}, ${t("plots.serial.after")} ${p.acf.after[0].toFixed(2)}`;
  }
  return p.series.map((s) => `${s.name ? `${s.name}: ` : ""}n = ${s.points.length}, ${timeLabel(s.points[0][0], p.time_unit)} – `
    + timeLabel(s.points[s.points.length - 1][0], p.time_unit)).join("; ");
}
