import { execSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

/**
 * Версия сборки для блока provenance (задание P4): на Cloudflare Pages —
 * CF_PAGES_COMMIT_SHA, локально — короткий хэш HEAD, без git — "dev".
 */
function appVersion(): string {
  const sha = process.env.CF_PAGES_COMMIT_SHA;
  if (sha) return sha.slice(0, 7);
  try {
    return execSync("git rev-parse --short=7 HEAD", { stdio: ["ignore", "pipe", "ignore"] })
      .toString().trim() || "dev";
  } catch {
    return "dev";
  }
}

/** Первые 12 знаков sha256 файла из public/; нет файла (vite без prebuild) — "dev". */
function fileVersion(path: string): string {
  const file = new URL(`./public/${path}`, import.meta.url);
  return existsSync(file) ? createHash("sha256").update(readFileSync(file)).digest("hex").slice(0, 12) : "dev";
}

/**
 * Хеш ядра — в адрес core.zip. Cloudflare подменяет наш no-cache на max-age=14400, и до 4 часов после выкладки
 * новый интерфейс работал со старым ядром (25.12.2026). Архив к этому моменту собран: `prebuild` и `dev`.
 */
const coreVersion = () => fileVersion("core/core.zip");

const entry = (page: string) => fileURLToPath(new URL(page, import.meta.url));

export default defineConfig({
  plugins: [react()],
  define: {
    __APP_VERSION__: JSON.stringify(appVersion()),
    __CORE_VERSION__: JSON.stringify(coreVersion()),
    __SELFCHECK_VERSION__: JSON.stringify(fileVersion("selfcheck/selfcheck.zip")),
    __BUILD_DATE__: JSON.stringify(new Date().toISOString()),
  },
  // Вторая страница сайта — /selfcheck/, самопроверка в браузере.
  build: { rollupOptions: { input: { main: entry("index.html"), selfcheck: entry("selfcheck/index.html") } } },
  // Pyodide грузится в Worker'е как внешний модуль (/pyodide/) — не бандлим.
  optimizeDeps: { exclude: ["pyodide"] },
  // Worker с Pyodide — ES-модуль: внутри динамический import pyodide.mjs.
  worker: { format: "es" },
  // fs.allow: страница замера (bench.html) берёт ../tools/bench_data.py.
  server: { port: 5173, open: true, fs: { allow: [".."] } },
});
