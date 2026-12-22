/** Бланд–Альтман (core/stats/bland_altman.py): разности с пределами согласия и одно измерение против другого. */
import type * as echarts from "echarts/core";
import { escapeHtml as esc } from "./escape";
import type { PlotBundle } from "./pyodide/bridge";
import { chart, seriesStyle } from "./styles";

type T = (key: string) => string;
export type Bland = NonNullable<PlotBundle["bland"]>;

const short = (v: number) => String(Number(v.toPrecision(4))).replace("-", "−");
const axis = { axisLabel: { color: chart.axis, hideOverlap: true }, nameTextStyle: { color: chart.axis },
  axisLine: { onZero: false, lineStyle: { color: chart.axisLine } }, splitLine: { show: false } };
const extent = (v: number[]) => [Math.min(...v), Math.max(...v)] as const;

/** Сдвиг, пределы, «нет разницы» и допуск, если он попадает на график. */
function lines(p: Bland, t: T, lo: number, hi: number) {
  const { color } = seriesStyle(0);
  const mark = (value: number, name: string, style: object) => ({ yAxis: value, name, lineStyle: style,
    label: { show: name !== "", position: "insideEndTop", color: chart.axis, formatter: name } });
  const limit = { color, type: "dashed", width: 1.5 };
  return [
    mark(p.bias[0], `${t("ba.bias")}: ${short(p.bias[0])}`, { color, type: "solid", width: 2 }),
    mark(p.lower[0], `${t("ba.lower")}: ${short(p.lower[0])}`, limit),
    mark(p.upper[0], `${t("ba.upper")}: ${short(p.upper[0])}`, limit),
    mark(p.ratio ? 1 : 0, "", { color: chart.ref, type: "solid", width: 1 }),
    ...(p.allowed ?? []).filter((v) => v > lo && v < hi).map((v, i) => ({ ...mark(v, i === 0 ? t("plots.bland.allowed") : "", { color: chart.ref, type: "dotted", width: 2 }),
      label: { show: i === 0, position: "insideStartTop", color: chart.axis, formatter: t("plots.bland.allowed") } })),
  ];
}

function limitsOption(p: Bland, t: T): echarts.EChartsCoreOption {
  const { color } = seriesStyle(0);
  const [a, b] = extent([...p.difference, ...p.lower, ...p.upper, p.ratio ? 1 : 0]);
  const lo = p.ratio ? a / (b / a) ** 0.06 : a - 0.06 * (b - a);
  const hi = p.ratio ? b * (b / a) ** 0.06 : b + 0.06 * (b - a);
  const wide = p.ratio && hi / lo > 3;
  const [x0, x1] = extent(p.mean);
  const line = (x: number) => (p.ratio ? Math.exp(p.trend![0] + p.trend![1] * Math.log(x)) : p.trend![0] + p.trend![1] * x);
  const steps = Array.from({ length: 41 }, (_, i) => x0 + ((x1 - x0) * i) / 40);
  const band = (ci: number[]) => [{ yAxis: ci[1] }, { yAxis: ci[2] }];
  return {
    animation: false,
    grid: { left: 16, right: 16, top: 34, bottom: 44, containLabel: true },
    tooltip: { trigger: "item", formatter: (q: any) => (Array.isArray(q.value)
      ? `${esc(p.units[q.dataIndex] ?? "")}<br/>${esc(p.first)}: ${short(p.a[q.dataIndex])}<br/>${esc(p.second)}: ${short(p.b[q.dataIndex])}` : "") },
    xAxis: { type: "value", scale: true, name: t("plots.bland.mean"), nameLocation: "middle", nameGap: 28, ...axis },
    // отношения рядом с 1 — на обычной оси: у логарифмической там нет делений
    yAxis: { type: wide ? "log" : "value", ...(wide ? { logBase: 2 } : {}), min: lo, max: hi,
      name: `${t(p.ratio ? "plots.bland.ratio" : "plots.bland.diff")}: ${p.first} ${p.ratio ? "/" : "−"} ${p.second}`, ...axis,
      nameTextStyle: { color: chart.axis, align: "left" },
      axisLabel: { color: chart.axis, showMinLabel: false, showMaxLabel: false, formatter: (v: number) => short(v) } },
    series: [
      { type: "scatter", data: p.mean.map((x, i) => [x, p.difference[i]]), symbolSize: 8, itemStyle: { color, opacity: 0.7 },
        markLine: { silent: true, symbol: "none", data: lines(p, t, lo, hi) },
        markArea: { silent: true, itemStyle: { color, opacity: 0.1 }, data: [band(p.bias), band(p.lower), band(p.upper)] } },
      ...(p.trend ? [{ type: "line", silent: true, showSymbol: false, data: steps.map((x) => [x, line(x)]), lineStyle: { color: chart.fit, width: 2 } }] : []),
    ],
  };
}

function lineOption(p: Bland, t: T): echarts.EChartsCoreOption {
  const [a, b] = extent([...p.a, ...p.b]);
  const pad = 0.04 * (b - a || 1);
  const ends = [a - pad, b + pad];
  const side = { type: "value", min: ends[0], max: ends[1], ...axis,
    axisLabel: { color: chart.axis, showMinLabel: false, showMaxLabel: false, hideOverlap: true, formatter: (v: number) => short(v) } };
  return {
    animation: false,
    grid: { left: 16, right: 16, top: 34, bottom: 44, containLabel: true },
    tooltip: { trigger: "item", formatter: (q: any) => (q.seriesType === "scatter"
      ? `${esc(p.units[q.dataIndex] ?? "")}<br/>${esc(p.first)}: ${short(q.value[1])}<br/>${esc(p.second)}: ${short(q.value[0])}` : "") },
    xAxis: { ...side, name: p.second, nameLocation: "middle", nameGap: 28 },
    yAxis: { ...side, name: p.first, nameTextStyle: { color: chart.axis, align: "left" } },
    series: [
      { type: "scatter", data: p.a.map((v, i) => [p.b[i], v]), symbolSize: 8, itemStyle: { color: seriesStyle(0).color, opacity: 0.7 } },
      { type: "line", silent: true, showSymbol: false, data: ends.map((v) => [v, v]), lineStyle: { color: chart.ref, width: 1.5 },
        endLabel: { show: true, formatter: t("plots.bland.same"), color: chart.axis, align: "right", offset: [-14, 44] } },
    ],
  };
}

export function blandItems(p: Bland, t: T) {
  return [
    { key: "bland_limits", title: t("plots.bland_limits"), option: limitsOption(p, t), height: 380 },
    { key: "bland_line", title: t("plots.bland_line"), option: lineOption(p, t), height: 360 },
  ];
}

/** Сводка для диктора. */
export function blandSummary(key: string, p: Bland, t: T): string {
  if (key === "bland_line") return `n = ${p.a.length}: ${p.first}, ${p.second}`;
  return `${t("ba.bias")} ${short(p.bias[0])}; ${t("ba.lower")} ${short(p.lower[0])}; ${t("ba.upper")} ${short(p.upper[0])}`;
}
