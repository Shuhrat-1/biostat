/** τ Кендалла (core/stats/kendall.py): точки, прямая Тейла–Сена и для сравнения — наименьшие квадраты. */
import type * as echarts from "echarts/core";
import { escapeHtml as esc } from "./escape";
import type { PlotBundle } from "./pyodide/bridge";
import { chart, seriesStyle } from "./styles";

type T = (key: string) => string;
export type Kendall = NonNullable<PlotBundle["kendall"]>;
type Names = PlotBundle["axis_names"];

const short = (v: number) => String(Number(v.toPrecision(4))).replace("-", "−");
const axis = { axisLabel: { color: chart.axis, hideOverlap: true }, nameTextStyle: { color: chart.axis },
  axisLine: { onZero: false, lineStyle: { color: chart.axisLine } }, splitLine: { show: false } };
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;

/** Одинаковые точки — одна, крупнее: [x, y, сколько]. */
function stacked(p: Kendall): number[][] {
  const seen = new Map<string, number[]>();
  p.x.forEach((x, i) => {
    const key = `${x}|${p.y[i]}`;
    const at = seen.get(key);
    if (at) at[2] += 1;
    else seen.set(key, [x, p.y[i], 1]);
  });
  return [...seen.values()];
}

function option(p: Kendall, t: T, names: Names): echarts.EChartsCoreOption {
  const { color } = seriesStyle(0);
  const [mx, my] = [mean(p.x), mean(p.y)];
  const ols = p.x.reduce((a, v, i) => a + (v - mx) * (p.y[i] - my), 0) / p.x.reduce((a, v) => a + (v - mx) ** 2, 0);
  const ends = [Math.min(...p.x), Math.max(...p.x)];
  const line = (name: string, f: (v: number) => number, style: object) => ({ type: "line", name, silent: true, showSymbol: false,
    data: ends.map((v) => [v, f(v)]), lineStyle: style, itemStyle: { color: (style as { color: string }).color } });
  const room = { min: (v: { min: number; max: number }) => v.min - 0.04 * (v.max - v.min), max: (v: { min: number; max: number }) => v.max + 0.04 * (v.max - v.min) };
  const label = { ...axis.axisLabel, showMinLabel: false, showMaxLabel: false, formatter: (v: number) => String(Number(v.toPrecision(6))).replace("-", "−") };
  const lines = p.slope === null ? [] : [
    line(t("plots.kendall.sen"), (v) => p.intercept! + p.slope! * v, { color: chart.fit, width: 2.5 }),
    line(t("plots.kendall.ols"), (v) => my + ols * (v - mx), { color: chart.ref, width: 1.5, type: "dashed" })];
  return {
    animation: false,
    legend: { top: 0, textStyle: { color: chart.axis }, data: lines.map((l) => l.name) },
    grid: { left: 24, right: 20, top: 56, bottom: 40, containLabel: true },
    tooltip: { trigger: "item", formatter: (q: any) => (q.seriesType !== "scatter" ? "" : [`${esc(names?.x ?? "x")}: ${short(q.value[0])}`,
      `${esc(names?.y ?? "y")}: ${short(q.value[1])}`, ...(q.value[2] > 1 ? [`${t("plots.kendall.count")}: ${q.value[2]}`] : [])].join("<br/>")) },
    xAxis: { type: "value", scale: true, name: names?.x ?? "x", nameLocation: "middle", nameGap: 28, ...axis, ...room, axisLabel: label }, // годы — без разделителя разрядов
    yAxis: { type: "value", scale: true, name: names?.y ?? "y", ...axis, ...room, axisLabel: label, nameTextStyle: { color: chart.axis, align: "left" } },
    series: [{ type: "scatter", data: stacked(p), symbolSize: (v: number[]) => Math.min(26, 9 * Math.sqrt(v[2])), itemStyle: { color, opacity: 0.75 } }, ...lines],
  };
}

export function kendallItems(p: Kendall, t: T, names: Names) {
  return [{ key: "kendall_line", title: t("plots.kendall_line"), option: option(p, t, names), height: 380 }];
}

/** Сводка для диктора. */
export function kendallSummary(p: Kendall, t: T): string {
  return `n = ${p.x.length}${p.slope === null ? "" : `; ${t("plots.kendall.sen")}: ${short(p.intercept!)} + ${short(p.slope)}·x`}`;
}
