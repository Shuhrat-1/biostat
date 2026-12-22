/**
 * Предел обнаружения (core/stats/tobit.py): обнаруженные значения точками, ненайденные — пустыми
 * треугольниками на своём пределе, средние модели с ДИ. Концентрации — на логарифмической оси.
 */
import type * as echarts from "echarts/core";
import { escapeHtml as esc } from "./escape";
import type { PlotBundle } from "./pyodide/bridge";
import { chart, seriesStyle } from "./styles";

type T = (key: string) => string;
export type Censored = NonNullable<PlotBundle["censored"]>;

const SPREAD = 0.24; // полуширина облака точек группы
const short = (v: number) => String(Number(v.toPrecision(3)));

/** Точки группы вокруг её места: сдвиг золотым сечением; row — ровным рядом (равные пределы). */
function cloud(values: number[], at: number, row = false): [number, number][] {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted.map((v, k) => [at - 0.08 + SPREAD * (2 * (row ? (k + 0.5) / sorted.length : (0.5 + k * 0.618034) % 1) - 1), v]);
}

/** Черта среднего и усы ДИ. */
function means(p: Censored, name: string): object {
  const data = p.groups.flatMap((g, i) => (g.mean === null ? [] : [[i + 0.3, g.mean, g.lower, g.upper]]));
  return { name, type: "custom", data, z: 5, itemStyle: { color: chart.fit }, encode: { x: 0, y: [1, 2, 3] },
    renderItem: (_: unknown, api: any) => {
      const [x, y] = api.coord([api.value(0), api.value(1)]);
      const low = api.coord([api.value(0), api.value(2)])[1], high = api.coord([api.value(0), api.value(3)])[1];
      const line = (x1: number, y1: number, x2: number, y2: number) => ({ type: "line", shape: { x1, y1, x2, y2 },
        style: { stroke: chart.fit, lineWidth: 1.4 } });
      return { type: "group", children: [line(x, low, x, high), line(x - 5, low, x + 5, low), line(x - 5, high, x + 5, high),
        { type: "rect", shape: { x: x - 4, y: y - 4, width: 8, height: 8 }, style: { fill: chart.fit } }] };
    } };
}

function yBounds(p: Censored): { min: number; max: number } {
  const all = p.groups.flatMap((g) => [...g.seen, ...g.limits, ...[g.lower, g.upper].filter((v): v is number => v !== null)]);
  const lo = Math.min(...all), hi = Math.max(...all);
  if (p.log) return { min: lo / 1.4, max: hi * 1.4 };
  const pad = (hi - lo) * 0.06 || 1;
  return { min: lo - pad, max: hi + pad };
}

function option(p: Censored, t: T): echarts.EChartsCoreOption {
  const names = p.groups.map((g) => g.name);
  const single = names.length === 1 && !names[0];
  const color = seriesStyle(0).color;
  const { min, max } = yBounds(p);
  const axis = { axisLabel: { color: chart.axis }, nameTextStyle: { color: chart.axis },
    axisLine: { lineStyle: { color: chart.axisLine } }, splitLine: { lineStyle: { color: chart.grid } } };
  const base = p.log && max / min > 200 ? 10 : 2;
  const ticks = p.log ? [base ** Math.ceil(Math.log(min) / Math.log(base)), base ** Math.floor(Math.log(max) / Math.log(base))] : [min, max];
  const room = 7 * Math.max(...ticks.map((v) => short(v).length)); // ширина подписей оси
  const labels = [t("plots.censored.seen"), t("plots.censored.limit"), t("plots.censored.mean")];
  return {
    animation: false,
    legend: { top: 0, type: "scroll", textStyle: { color: chart.axis }, data: [
      { name: labels[0], icon: "circle" }, { name: labels[1], icon: "triangle" }, { name: labels[2], icon: "rect" }] },
    grid: { left: 30, right: 16, top: 40, bottom: 16, containLabel: true },
    tooltip: { trigger: "item", formatter: (q: any) => {
      const [x, v, lower, upper] = q.value as number[];
      const g = names[Math.round(x)] ?? "";
      const what = q.seriesIndex === 1 ? `&lt; ${short(v)}` : short(v);
      return `${g ? `<b>${esc(g)}</b><br/>` : ""}${what}${q.seriesIndex === 2 ? ` [${short(lower)}; ${short(upper)}]` : ""}`;
    } },
    xAxis: { type: "value", min: -0.5, max: names.length - 0.5, interval: 0.5, ...axis, splitLine: { show: false }, axisTick: { show: false },
      axisLabel: { color: chart.axis, hideOverlap: false, interval: 0, width: 110, overflow: "truncate",
        formatter: (v: number) => (Number.isInteger(v) && !single ? names[v] ?? "" : "") } },
    yAxis: { type: p.log ? "log" : "value", ...(p.log ? { logBase: base } : {}), min, max, name: p.value_name,
      nameLocation: "middle", nameGap: room + 16, ...axis, axisLine: { onZero: false, lineStyle: { color: chart.axisLine } },
      axisLabel: { color: chart.axis, showMinLabel: false, showMaxLabel: false, formatter: short } },
    series: [
      { name: labels[0], type: "scatter", symbolSize: 7, z: 3, itemStyle: { color, opacity: 0.7 },
        data: p.groups.flatMap((g, i) => cloud(g.seen, i)) },
      { name: labels[1], type: "scatter", symbol: "triangle", symbolRotate: 180, symbolSize: 9, z: 4,
        itemStyle: { color: "transparent", borderColor: seriesStyle(1).color, borderWidth: 1.5 },
        data: p.groups.flatMap((g, i) => cloud(g.limits, i, true)) },
      means(p, labels[2]),
    ],
  };
}

export function censoredItems(p: Censored, t: T) {
  return [{ key: "censored", title: t("plots.censored"), option: option(p, t), height: 380 }];
}

/** Сводка для диктора: сколько обнаружено и среднее каждой группы. */
export function censoredSummary(p: Censored, t: T): string {
  return p.groups.map((g) => `${g.name ? `${g.name}: ` : ""}${t("plots.censored.seen")} ${g.seen.length}/${g.seen.length + g.limits.length}, `
    + `${t("lod.mean")} ${g.mean === null ? "—" : short(g.mean)}`).join("; ");
}

// --- Каплан–Мейер: доля проб не выше значения -------------------------------------------------

export type Cdf = NonNullable<PlotBundle["cdf"]>;
type CdfGroup = Cdf["groups"][number];
const MAX_BANDS = 3; // полос больше — они закрывают кривые

/** Ступеньки вправо: доля держится до следующего значения; i — столбец (1 — доля, 2 и 3 — ДИ). */
function stairs(g: CdfGroup, i: 1 | 2 | 3, end: number): [number, number][] {
  const rows = g.steps.filter((r) => r[i] !== null).map((r) => [r[0], r[i]] as [number, number]);
  const out = rows.flatMap(([x, y], k) => (k ? [[x, rows[k - 1][1]], [x, y]] : [[x, y]]) as [number, number][]);
  // Левее первого значения доля известна, только когда всё обнаружено: кривая встаёт с нуля.
  if (g.unresolved < 1e-9 && rows.length) out.unshift([rows[0][0], 0]);
  return rows.length ? [...out, [end, rows[rows.length - 1][1]]] : out;
}

function shareAt(g: CdfGroup, x: number): number | null {
  const past = g.steps.filter((r) => (r[0] as number) <= x);
  return past.length ? (past[past.length - 1][1] as number) : g.unresolved < 1e-9 ? 0 : null;
}

function cdfBand(g: CdfGroup, color: string, end: number): object {
  const outline = [...stairs(g, 3, end), ...stairs(g, 2, end).reverse()];
  return { type: "custom", silent: true, z: 1, clip: true, data: [[outline[0]?.[0] ?? end, 0]],
    renderItem: (_: unknown, api: any) => ({ type: "polygon", shape: { points: outline.map((q) => api.coord(q)) },
      style: { fill: color, opacity: 0.12 } }) };
}

function cdfOption(p: Cdf, t: T): echarts.EChartsCoreOption {
  const single = p.groups.length === 1;
  const all = [...p.groups.flatMap((g) => g.steps.map((r) => r[0] as number)), ...p.thresholds.filter((v) => !p.log || v > 0)];
  const lo = Math.min(...all), hi = Math.max(...all);
  const pad = (hi - lo) * 0.04 || 1;
  const min = p.log ? lo / 1.25 : lo - pad, max = p.log ? hi * 1.25 : hi + pad;
  const axis = { axisLabel: { color: chart.axis }, nameTextStyle: { color: chart.axis },
    axisLine: { lineStyle: { color: chart.axisLine } }, splitLine: { lineStyle: { color: chart.grid } } };
  const lines: Record<string, unknown>[] = p.groups.map((g, i) => ({ name: single ? t("plots.cdf.y") : g.name, type: "line", z: 3,
    showSymbol: false, data: stairs(g, 1, max), itemStyle: { color: seriesStyle(i).color },
    lineStyle: { color: seriesStyle(i).color, width: 2.2, type: seriesStyle(i).lineType } }));
  lines[0].markLine = { silent: true, symbol: "none", label: { show: false }, data: [
    { yAxis: 0.5, lineStyle: { color: chart.ref, type: "dashed", width: 1 } },
    ...p.thresholds.map((v) => ({ xAxis: v, lineStyle: { color: chart.outlier, type: "solid", width: 1.2 } }))] };
  const marks = p.groups.map((g, i) => ({ name: single ? t("plots.cdf.y") : g.name, type: "scatter", symbol: "triangle", symbolRotate: 180,
    symbolSize: 9, z: 4, silent: true, data: g.limits,
    itemStyle: { color: "#ffffff", borderColor: seriesStyle(i).color, borderWidth: 1.5 } }));
  const bands = p.groups.length <= MAX_BANDS ? p.groups.map((g, i) => cdfBand(g, seriesStyle(i).color, max)) : [];
  return {
    animation: false,
    legend: { show: !single, type: "scroll", top: 0, textStyle: { color: chart.axis }, data: p.groups.map((g) => g.name) },
    grid: { left: 58, right: 24, top: single ? 16 : 36, bottom: 50 },
    tooltip: { trigger: "axis", axisPointer: { type: "line", snap: false }, formatter: (qs: any) => {
      const at = Number((Array.isArray(qs) ? qs[0] : qs)?.axisValue);
      if (!Number.isFinite(at)) return "";
      return `<b>${esc(p.value_name)} ${short(at)}</b><br/>` + p.groups.map((g, i) => {
        const v = shareAt(g, at);
        return `<span style="color:${seriesStyle(i).color}">●</span> ${single ? "" : `${esc(g.name)}: `}${v === null ? "—" : `${(100 * v).toFixed(0)}%`}`;
      }).join("<br/>");
    } },
    xAxis: { type: p.log ? "log" : "value", ...(p.log ? { logBase: max / min > 200 ? 10 : 2 } : {}), min, max, name: p.value_name,
      nameLocation: "middle", nameGap: 28, ...axis, splitLine: { show: false },
      axisLabel: { color: chart.axis, showMinLabel: false, showMaxLabel: false, hideOverlap: true, formatter: short } },
    yAxis: { type: "value", min: 0, max: 1, name: t("plots.cdf.y"), nameLocation: "middle", nameGap: 40, ...axis,
      axisLine: { onZero: false, lineStyle: { color: chart.axisLine } }, axisLabel: { color: chart.axis, formatter: (v: number) => `${Math.round(100 * v)}%` } },
    series: [...bands, ...lines, ...marks],
  };
}

export function cdfItems(p: Cdf, t: T) {
  return [{ key: "cdf", title: t("plots.cdf"), option: cdfOption(p, t), height: 390 }];
}

/** Сводка для диктора: медиана каждой группы или «ниже предела». */
export function cdfSummary(p: Cdf, t: T): string {
  return p.groups.map((g) => `${g.name ? `${g.name}: ` : ""}${t("lod.median")} `
    + (g.median === null ? `< ${short(g.steps[0][0] as number)}` : short(g.median))).join("; ");
}
