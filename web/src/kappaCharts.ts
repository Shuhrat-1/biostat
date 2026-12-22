/** Каппа Коэна (core/stats/kappa.py): таблица оценок двух наблюдателей и частота категорий у каждого. */
import type * as echarts from "echarts/core";
import { escapeHtml as esc } from "./escape";
import type { PlotBundle } from "./pyodide/bridge";
import { c, chart, seriesStyle } from "./styles";

type T = (key: string) => string;
export type Raters = NonNullable<PlotBundle["raters"]>;

const axis = { axisLabel: { color: chart.axis, hideOverlap: true }, nameTextStyle: { color: chart.axis },
  axisLine: { lineStyle: { color: chart.axisLine } }, axisTick: { show: false } };
const total = (row: number[]) => row.reduce((a, b) => a + b, 0);
const column = (p: Raters, j: number) => total(p.counts.map((row) => row[j]));

/** Цвет клетки: от почти белого до цвета ряда; прозрачность сделала бы бледной и подпись. */
function tint(color: string, share: number): string {
  const part = 0.06 + 0.94 * share;
  const mixed = [1, 3, 5].map((i) => Math.round(255 + (parseInt(color.slice(i, i + 2), 16) - 255) * part));
  return `rgb(${mixed.join(",")})`;
}

function tableOption(p: Raters, t: T): echarts.EChartsCoreOption {
  const top = Math.max(1, ...p.counts.flat());
  const { color } = seriesStyle(0);
  return {
    animation: false,
    grid: { left: 40, right: 24, top: 12, bottom: 44, containLabel: true },
    tooltip: { trigger: "item", formatter: (q: any) => `${esc(p.first)}: ${esc(p.levels[q.value[1]])}<br/>`
      + `${esc(p.second)}: ${esc(p.levels[q.value[0]])}<br/>${t("plots.raters.n")}: ${q.value[2]}` },
    xAxis: { type: "category", data: p.levels, name: p.second, nameLocation: "middle", nameGap: 28, ...axis },
    yAxis: { type: "category", data: p.levels, inverse: true, name: p.first, nameLocation: "middle", nameRotate: 90,
      nameGap: 16 + 7 * Math.min(14, Math.max(...p.levels.map((x) => x.length))), ...axis },
    series: [{ type: "heatmap",
      data: p.counts.flatMap((row, i) => row.map((n, j) => ({ value: [j, i, n],
        itemStyle: { color: tint(color, n / top), borderColor: i === j ? c.text : c.panel, borderWidth: 2 },
        label: { color: n / top > 0.55 ? c.panel : c.text } })))
        .sort((u, v) => Number(u.value[0] === u.value[1]) - Number(v.value[0] === v.value[1])), // рамки диагонали — поверх соседей
      label: { show: true, formatter: (q: any) => String(q.value[2]) } }],
  };
}

function useOption(p: Raters, t: T): echarts.EChartsCoreOption {
  const bar = (name: string, data: number[], i: number) => ({ name, type: "bar", data, barMaxWidth: 34,
    itemStyle: { color: seriesStyle(i).color }, label: { show: true, position: "top", color: chart.axis } });
  return {
    animation: false,
    legend: { top: 0, textStyle: { color: chart.axis } },
    grid: { left: 16, right: 16, top: 46, bottom: 16, containLabel: true },
    tooltip: { trigger: "axis" },
    xAxis: { type: "category", data: p.levels, ...axis },
    yAxis: { type: "value", name: t("plots.raters.n"), minInterval: 1, ...axis, splitLine: { lineStyle: { color: chart.grid } } },
    series: [bar(p.first, p.counts.map(total), 0), bar(p.second, p.levels.map((_, j) => column(p, j)), 1)],
  };
}

export function raterItems(p: Raters, t: T) {
  return [
    { key: "raters_table", title: t("plots.raters_table"), option: tableOption(p, t), height: Math.max(220, 46 * p.levels.length + 90) },
    { key: "raters_use", title: t("plots.raters_use"), option: useOption(p, t), height: 280 },
  ];
}

/** Сводка для диктора. */
export function raterSummary(key: string, p: Raters, t: T): string {
  if (key === "raters_table") return `${t("kap.share")}: ${p.counts.reduce((a, row, i) => a + row[i], 0)} / ${total(p.counts.flat())}`;
  return p.levels.map((x, j) => `${x}: ${total(p.counts[j])} / ${column(p, j)}`).join("; ");
}
