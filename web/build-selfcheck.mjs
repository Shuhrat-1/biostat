/**
 * Архив для страницы /selfcheck/: эталоны R и код сверки, тот же, что в pytest.
 *
 * Собирается при каждой сборке сайта и в git не лежит (web/public/selfcheck/ в .gitignore): после
 * `python tools/r_check.py --accept` новый эталон попадает на страницу сам. Пути — как в репозитории,
 * поэтому tools/r_check.py и tools/edge_check.py работают в браузере без изменений.
 */

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import AdmZip from "adm-zip";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const out = join(root, "web", "public", "selfcheck", "selfcheck.zip");

// Список читает и tests/test_selfcheck.py.
export const FILES = [
  "tools/r_check.py",
  "tools/edge_check.py",
  "tests/__init__.py",
  "tests/edge_tables.py",
  "tests/edge_outcomes.json",
  "web/src/pyodide/bridge.ts",
];

const golden = readdirSync(join(root, "tests", "golden")).filter((f) => f.endsWith(".json")).sort();
const zip = new AdmZip();
for (const name of [...FILES, ...golden.map((f) => `tests/golden/${f}`)]) {
  zip.addFile(name, readFileSync(join(root, name)));
  zip.getEntry(name).header.time = new Date(1980, 0, 1); // архив зависит только от содержимого
}
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, zip.toBuffer());
console.log(`selfcheck.zip: эталонов ${golden.length}`);
