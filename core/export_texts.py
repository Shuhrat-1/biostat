"""Тексты выгруженного скрипта и ноутбука на языке интерфейса (ru/en/pt)."""

TEXTS: dict[str, dict[str, str]] = {
    "ru": {
        "title": "воспроизводимый расчёт",
        "method": "Метод", "data": "Данные", "lines": "строк", "core": "Ядро",
        "env": "Среда сайта", "computed": "Расчёт на сайте",
        "no_data": "без файла данных (планирование)",
        "run_help": ("Запуск (Python 3.12; Windows):\n"
                     "    py -3.12 -m venv .venv\n"
                     "    .venv\\Scripts\\activate\n"
                     "    pip install -r requirements.txt\n"
                     "    python analysis.py\n"
                     "macOS и Linux: python3.12 -m venv .venv && source .venv/bin/activate"),
        "pyarrow_comment": "pandas 2.2 предупреждает о будущей зависимости pyarrow — на расчёт это не влияет.",
        "labels_comment": "Подписи как на сайте: ключ ядра → название (таблицы, колонки, члены модели, статистики).",
        "label_doc": "Название по ключу ядра; без подписи — сам ключ.",
        "j_title": "журнал анализа", "j_runs": "Прогонов", "j_run": "Прогон", "j_on_site": "На сайте",
        "j_data_note": "Один файл на весь журнал: журнал начинается заново с новым файлом.",
        "j_types_note": "Перед этим прогоном меняли типы колонок — таблица читается заново с его настройками.",
        "j_summary": "Сводка", "j_col_run": "прогон", "j_col_method": "метод", "j_col_ok": "совпал с сайтом",
        "j_nb_setup": "Ноутбук лежит в одной папке с `biostat_core.zip`; «Run All» повторяет все прогоны и сверяет каждый с сайтом.",
        "j_all_ok": "Все прогоны совпадают с BioStat.", "j_not_all": "Не все прогоны совпали с BioStat.",
        "j_run_help": "Запуск: как у analysis.py, но python journal.py",
        "core_comment": "ядро BioStat — тот же код, что на сайте",
        "data_comment": "Данные — текст файла, загруженного в BioStat",
        "parse_comment": "Как BioStat прочитал файл: разделитель, десятичный знак, заголовок, типы колонок.",
        "module_comment": "функция ядра, которую вызывает сайт",
        "kind_comment": "как роли превращаются в аргументы функции (core/runner.py)",
        "columns_comment": "роли: слот формы → колонка",
        "seed_comment": "seed перестановок, с которым считал сайт",
        "expected_comment": "Числа, которые показал сайт; check() сверяет с ними расчёт на этом компьютере.",
        "show_doc": "Статистики, замечания и таблицы результата — как на сайте, без графиков.",
        "check_doc": "Сверка с сайтом: относительная разница не больше rtol (1e-9 — те же версии пакетов).",
        "ok": "Совпадает с BioStat.", "bad_msg": "Расходится с BioStat (получено, на сайте):",
        "nb_setup": "Ноутбук лежит в одной папке с `biostat_core.zip`; окружение — `pip install -r requirements.txt` (Python 3.12).",
        "nb_data": "Данные", "nb_run": "Расчёт", "nb_check": "Сверка с сайтом",
        "req_comment": "версии пакетов среды, в которой считал сайт",
    },
    "en": {
        "title": "reproducible analysis",
        "method": "Method", "data": "Data", "lines": "rows", "core": "Core",
        "env": "Site environment", "computed": "Computed on the site",
        "no_data": "no data file (planning)",
        "run_help": ("How to run (Python 3.12; Windows):\n"
                     "    py -3.12 -m venv .venv\n"
                     "    .venv\\Scripts\\activate\n"
                     "    pip install -r requirements.txt\n"
                     "    python analysis.py\n"
                     "macOS and Linux: python3.12 -m venv .venv && source .venv/bin/activate"),
        "pyarrow_comment": "pandas 2.2 warns about the future pyarrow dependency — it does not affect the computation.",
        "labels_comment": "Labels as on the site: core key → name (tables, columns, model terms, statistics).",
        "label_doc": "Name for a core key; the key itself when there is no label.",
        "j_title": "analysis journal", "j_runs": "Runs", "j_run": "Run", "j_on_site": "On the site",
        "j_data_note": "One file for the whole journal: the journal starts anew with a new file.",
        "j_types_note": "Column types were changed before this run — the table is read again with its settings.",
        "j_summary": "Summary", "j_col_run": "run", "j_col_method": "method", "j_col_ok": "matches the site",
        "j_nb_setup": "Keep the notebook in the same folder as `biostat_core.zip`; “Run All” repeats every run and checks each against the site.",
        "j_all_ok": "All runs match BioStat.", "j_not_all": "Not all runs match BioStat.",
        "j_run_help": "How to run: as for analysis.py, but python journal.py",
        "core_comment": "the BioStat core — the same code as on the site",
        "data_comment": "Data — the text of the file uploaded to BioStat",
        "parse_comment": "How BioStat read the file: delimiter, decimal mark, header, column types.",
        "module_comment": "the core function the site calls",
        "kind_comment": "how roles become function arguments (core/runner.py)",
        "columns_comment": "roles: form slot → column",
        "seed_comment": "the permutation seed the site used",
        "expected_comment": "Numbers the site showed; check() compares the computation on this computer with them.",
        "show_doc": "Statistics, notes and result tables — as on the site, without plots.",
        "check_doc": "Check against the site: relative difference at most rtol (1e-9 — same package versions).",
        "ok": "Matches BioStat.", "bad_msg": "Differs from BioStat (got, on the site):",
        "nb_setup": "Keep the notebook in the same folder as `biostat_core.zip`; environment — `pip install -r requirements.txt` (Python 3.12).",
        "nb_data": "Data", "nb_run": "Analysis", "nb_check": "Check against the site",
        "req_comment": "package versions of the environment the site computed in",
    },
    "pt": {
        "title": "cálculo reprodutível",
        "method": "Método", "data": "Dados", "lines": "linhas", "core": "Núcleo",
        "env": "Ambiente do site", "computed": "Calculado no site",
        "no_data": "sem ficheiro de dados (planeamento)",
        "run_help": ("Como executar (Python 3.12; Windows):\n"
                     "    py -3.12 -m venv .venv\n"
                     "    .venv\\Scripts\\activate\n"
                     "    pip install -r requirements.txt\n"
                     "    python analysis.py\n"
                     "macOS e Linux: python3.12 -m venv .venv && source .venv/bin/activate"),
        "pyarrow_comment": "o pandas 2.2 avisa sobre a futura dependência do pyarrow — não afeta o cálculo.",
        "labels_comment": "Rótulos como no site: chave do núcleo → nome (tabelas, colunas, termos do modelo, estatísticas).",
        "label_doc": "Nome para a chave do núcleo; sem rótulo — a própria chave.",
        "j_title": "diário da análise", "j_runs": "Execuções", "j_run": "Execução", "j_on_site": "No site",
        "j_data_note": "Um ficheiro para todo o diário: o diário recomeça com um novo ficheiro.",
        "j_types_note": "Os tipos das colunas foram alterados antes desta execução — a tabela é lida de novo com as suas definições.",
        "j_summary": "Resumo", "j_col_run": "execução", "j_col_method": "método", "j_col_ok": "coincide com o site",
        "j_nb_setup": "Mantenha o notebook na mesma pasta que `biostat_core.zip`; «Run All» repete todas as execuções e verifica cada uma com o site.",
        "j_all_ok": "Todas as execuções coincidem com o BioStat.", "j_not_all": "Nem todas as execuções coincidem com o BioStat.",
        "j_run_help": "Como executar: como analysis.py, mas python journal.py",
        "core_comment": "o núcleo do BioStat — o mesmo código do site",
        "data_comment": "Dados — o texto do ficheiro carregado no BioStat",
        "parse_comment": "Como o BioStat leu o ficheiro: separador, marca decimal, cabeçalho, tipos das colunas.",
        "module_comment": "a função do núcleo que o site chama",
        "kind_comment": "como os papéis se tornam argumentos da função (core/runner.py)",
        "columns_comment": "papéis: campo do formulário → coluna",
        "seed_comment": "a semente das permutações usada pelo site",
        "expected_comment": "Números que o site mostrou; check() compara com eles o cálculo neste computador.",
        "show_doc": "Estatísticas, notas e tabelas do resultado — como no site, sem gráficos.",
        "check_doc": "Verificação com o site: diferença relativa até rtol (1e-9 — mesmas versões dos pacotes).",
        "ok": "Coincide com o BioStat.", "bad_msg": "Difere do BioStat (obtido, no site):",
        "nb_setup": "Mantenha o notebook na mesma pasta que `biostat_core.zip`; ambiente — `pip install -r requirements.txt` (Python 3.12).",
        "nb_data": "Dados", "nb_run": "Cálculo", "nb_check": "Verificação com o site",
        "req_comment": "versões dos pacotes do ambiente em que o site calculou",
    },
}
