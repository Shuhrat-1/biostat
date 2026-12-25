/**
 * Отказы ядра, которые приходят текстом (raise ValueError), а не кодом предупреждения: русский текст → en и pt.
 * {1}, {2} — подставленные значения (имена колонок, уровни, числа). Полноту сверяет tests/test_core_errors.py.
 */
export type ErrorLang = "ru" | "en" | "pt";

export const CORE_ERRORS: Array<[ru: string, en: string, pt: string]> = [
  // Колонки и группы
  ["Нет колонки: {1}", "No such column: {1}", "Não existe a coluna: {1}"],
  ["Не числовые колонки: {1}", "Not numeric columns: {1}", "Colunas não numéricas: {1}"],
  ["Нет числовых колонок: {1}", "No numeric columns: {1}", "Não há colunas numéricas: {1}"],
  ["Нужно хотя бы две числовые колонки", "At least two numeric columns are needed", "São precisas pelo menos duas colunas numéricas"],
  ["Нужны хотя бы две колонки одного типа: числа или оценки", "At least two columns of the same type are needed: numbers or ratings", "São precisas pelo menos duas colunas do mesmo tipo: números ou classificações"],
  ["Каппа Коэна сравнивает двух наблюдателей: выберите две колонки оценок", "Cohen’s kappa compares two observers: choose two rating columns", "O kappa de Cohen compara dois observadores: escolha duas colunas de classificações"],
  ["Выберите две разные колонки: по одной на способ измерения", "Choose two different columns, one per measurement method", "Escolha duas colunas diferentes, uma por método de medição"],
  ["Выберите две разные колонки: у каждого наблюдателя своя", "Choose two different columns, one per observer", "Escolha duas colunas diferentes, uma por observador"],
  ["Нужно минимум 2 группы в выбранной колонке", "The chosen column must contain at least 2 groups", "A coluna escolhida deve ter pelo menos 2 grupos"],
  ["Нужно ровно 2 группы, найдено {1}: {2}", "Exactly 2 groups are needed, found {1}: {2}", "São precisos exatamente 2 grupos, foram encontrados {1}: {2}"],
  ["Группы «{1}» нет в данных: {2}", "Group “{1}” is not in the data: {2}", "O grupo «{1}» não está nos dados: {2}"],
  ["Стандарт «{1}» не найден; стандарты: {2}", "Check “{1}” not found; the checks are: {2}", "Testemunha «{1}» não encontrada; as testemunhas são: {2}"],
  ["Стандарт «{1}» не найден; уровни: {2}", "Standard “{1}” not found; levels: {2}", "Padrão «{1}» não encontrado; níveis: {2}"],
  ["Контроль «{1}» не найден; уровни: {2}", "Control “{1}” not found; levels: {2}", "Controlo «{1}» não encontrado; níveis: {2}"],
  ["Значения «{1}» в колонке признака нет: {2}", "Value “{1}” is not in the indicator column: {2}", "O valor «{1}» não está na coluna indicadora: {2}"],
  ["Значения «{1}» в колонке события нет: {2}", "Value “{1}” is not in the event column: {2}", "O valor «{1}» não está na coluna do evento: {2}"],
  ["Категории не из списка уровней: {1}", "Categories missing from the list of levels: {1}", "Categorias que não estão na lista de níveis: {1}"],
  ["Уровни фактора должны быть числами (дозы, концентрации)", "The factor levels must be numbers (doses, concentrations)", "Os níveis do fator devem ser números (doses, concentrações)"],
  ["У субъекта несколько значений в одном условии: нужна одна ячейка субъект × условие (усредните повторности заранее)", "A subject has several values under one condition: one value per subject × condition is needed (average the replicates first)", "Um sujeito tem vários valores na mesma condição: é preciso um valor por sujeito × condição (calcule antes a média das repetições)"],
  ["Нужно не меньше {1} сортов и {2} сред: найдено {3} × {4}", "At least {1} genotypes and {2} environments are needed: found {3} × {4}", "São precisos pelo menos {1} genótipos e {2} ambientes: foram encontrados {3} × {4}"],
  ["{1} нужна полная таблица сорт × среда; нет данных: {2}", "The method needs a complete genotype × environment table; no data for: {2}", "O método precisa de uma tabela genótipo × ambiente completa; faltam dados para: {2}"],
  ["Парный тест требует выборки равной длины", "A paired test needs samples of equal length", "O teste emparelhado precisa de amostras do mesmo tamanho"],
  ["Тест Уилкоксона требует выборки равной длины", "The Wilcoxon test needs samples of equal length", "O teste de Wilcoxon precisa de amostras do mesmo tamanho"],
  ["Время должно быть числом или датой", "Time must be a number or a date", "O tempo deve ser um número ou uma data"],
  ["Моменты времени не могут быть отрицательными", "Times cannot be negative", "Os tempos não podem ser negativos"],
  ["Нет остаточных степеней свободы", "No residual degrees of freedom", "Não há graus de liberdade residuais"],
  // Преобразования
  ["{1}: нужно x + c > 0", "{1}: x + c > 0 is required", "{1}: é preciso x + c > 0"],
  ["sqrt: нужно x + c ≥ 0", "sqrt: x + c ≥ 0 is required", "sqrt: é preciso x + c ≥ 0"],
  ["log определён только для y + c > 0", "log is defined only for y + c > 0", "log só está definido para y + c > 0"],
  ["√ определён только для y + c ≥ 0", "√ is defined only for y + c ≥ 0", "√ só está definida para y + c ≥ 0"],
  ["logit определён для 0 < y < {1} (с учётом сдвига)", "logit is defined for 0 < y < {1} (with the shift included)", "logit está definido para 0 < y < {1} (com o deslocamento incluído)"],
  // Поля формы
  ["Не удалось разобрать числа: {1}. Разделяйте их точкой с запятой: 3,5; 12", "Could not read the numbers: {1}. Separate them with a semicolon: 3.5; 12", "Não foi possível ler os números: {1}. Separe-os com ponto e vírgula: 3,5; 12"],
  ["Ожидалось имя=значение: {1}", "Expected name=value: {1}", "Esperava-se nome=valor: {1}"],
  ["Не заданы значения: {1}", "Values not given: {1}", "Valores não indicados: {1}"],
  ["Начальные значения не заданы для: {1}", "Starting values not given for: {1}", "Valores iniciais não indicados para: {1}"],
  ["Допустимая разница «{1}» должна быть числом больше нуля", "The allowed difference “{1}” must be a number above zero", "A diferença admissível «{1}» deve ser um número maior do que zero"],
  ["Предел обнаружения — одно положительное число", "The detection limit is a single positive number", "O limite de deteção é um único número positivo"],
  ["Задайте границу эквивалентности c > 0 (absolute или percent)", "Give the equivalence limit c > 0 (absolute or percent)", "Indique o limite de equivalência c > 0 (absolute ou percent)"],
  ["Вероятности для дозы — в (0, 1)", "Probabilities for the dose must lie in (0, 1)", "As probabilidades para a dose devem estar em (0, 1)"],
  ["var_power: 0 (оценить) или 1 < p < 2", "var_power: 0 (estimate it) or 1 < p < 2", "var_power: 0 (estimar) ou 1 < p < 2"],
  ["link для {1}: {2}", "link for {1}: {2}", "link para {1}: {2}"],
  ["Пороги Fin и Fout должны быть > 0", "The Fin and Fout thresholds must be > 0", "Os limiares Fin e Fout devem ser > 0"],
  // Контрасты и сравнения
  ["Не задан ни один контраст", "No contrast given", "Nenhum contraste indicado"],
  ["Уровень «{1}» не найден; есть: {2}", "Level “{1}” not found; available: {2}", "Nível «{1}» não encontrado; existem: {2}"],
  ["Контрасты в факторной структуре должны быть ортогональны", "Contrasts in a factorial structure must be orthogonal", "Os contrastes numa estrutura fatorial devem ser ortogonais"],
  ["Контраст «{1}»: сумма коэффициентов должна быть 0", "Contrast “{1}”: the coefficients must sum to 0", "Contraste «{1}»: a soma dos coeficientes deve ser 0"],
  ["Контраст «{1}»: все коэффициенты нулевые", "Contrast “{1}”: all coefficients are zero", "Contraste «{1}»: todos os coeficientes são zero"],
  ["Пустой набор уровней в «{1}»", "Empty set of levels in “{1}”", "Conjunto de níveis vazio em «{1}»"],
  ["Ожидалось «уровень=коэффициент» или «… vs …»: «{1}»", "Expected “level=coefficient” or “… vs …”: “{1}”", "Esperava-se «nível=coeficiente» ou «… vs …»: «{1}»"],
  ["Нужно ≥ 2 уровней с долями", "At least 2 levels with proportions are needed", "São precisos pelo menos 2 níveis com proporções"],
  ["Ожидалось «уровень=доля»: «{1}»", "Expected “level=proportion”: “{1}”", "Esperava-se «nível=proporção»: «{1}»"],
  ["Доля уровня «{1}» должна быть > 0", "The proportion of level “{1}” must be > 0", "A proporção do nível «{1}» deve ser > 0"],
  ["Для метода Даннета укажите контрольный уровень", "Dunnett’s method needs a control level", "O método de Dunnett precisa de um nível de controlo"],
  ["Тьюки, aLSD и Скотт–Нотт — только двусторонние", "Tukey, aLSD and Scott–Knott are two-sided only", "Tukey, aLSD e Scott–Knott são só bilaterais"],
  ["Скотт–Нотт группирует все средние: контроль не задаётся", "Scott–Knott groups all the means: no control is set", "Scott–Knott agrupa todas as médias: não se indica controlo"],
  ["Односторонняя альтернатива — только для сравнений с контролем", "A one-sided alternative is only for comparisons with a control", "A alternativa unilateral é só para comparações com um controlo"],
  ["aLSD требует ≥ 3 уровней (q для t − 1 групп)", "aLSD needs at least 3 levels (q for t − 1 groups)", "aLSD precisa de pelo menos 3 níveis (q para t − 1 grupos)"],
  ["Поправка для пар: {1}", "Correction for pairs: {1}", "Correção para os pares: {1}"],
  // Модели
  ["Отклик не может быть объясняющей переменной", "The response cannot be an explanatory variable", "A resposta não pode ser variável explicativa"],
  ["Подмодель — часть переменных полной модели, хотя бы одной меньше: {1}", "A submodel uses some of the variables of the full model, at least one fewer: {1}", "Um submodelo usa parte das variáveis do modelo completo, pelo menos uma a menos: {1}"],
  ["Обязательные члены должны входить в список переменных", "Required terms must be in the list of variables", "Os termos obrigatórios devem estar na lista de variáveis"],
  ["Не больше {1} кандидатов (2^q моделей)", "No more than {1} candidates (2^q models)", "No máximo {1} candidatos (2^q modelos)"],
  ["Укажите модели: «x1 + x2 | x1»", "Give the models: “x1 + x2 | x1”", "Indique os modelos: «x1 + x2 | x1»"],
  ["Перечисли модели через запятую", "List the models separated by commas", "Enumere os modelos separados por vírgulas"],
  ["Неизвестная модель {1}: {2}", "Unknown model {1}: {2}", "Modelo desconhecido {1}: {2}"],
  ["Нужны 2–{1} числовые объясняющие переменные (variables = «x1, x2[, x3 …]»)", "2 to {1} numeric explanatory variables are needed (variables = “x1, x2[, x3 …]”)", "São precisas de 2 a {1} variáveis explicativas numéricas (variables = «x1, x2[, x3 …]»)"],
  ["Квадратура — только для одного случайного фактора", "Quadrature works with a single random factor only", "A quadratura só funciona com um único fator aleatório"],
  // Планирование
  ["Нужно 2–{1} неотрицательных компонент: блок, единица, …", "2 to {1} non-negative components are needed: block, unit, …", "São precisas de 2 a {1} componentes não negativas: bloco, unidade, …"],
  ["Задайте хотя бы одну схему", "Give at least one scheme", "Indique pelo menos um esquema"],
  ["Схема {1}: нужно n_T ≥ 2, n_R ≥ 2 и {2} чисел подвыборки ≥ 1", "Scheme {1}: n_T ≥ 2, n_R ≥ 2 and {2} subsample sizes ≥ 1 are needed", "Esquema {1}: são precisos n_T ≥ 2, n_R ≥ 2 e {2} tamanhos de subamostra ≥ 1"],
];

const LIMITS = { en: "A setting is out of range: ", pt: "Um parâmetro está fora dos limites: " };

/** Регулярное выражение из шаблона: {1} — любой текст, остальное — буквально. */
function pattern(template: string): RegExp {
  const parts = template.split(/\{\d\}/).map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  return new RegExp(`^${parts.join("([\\s\\S]*?)")}$`);
}

/** Сообщение ядра на языке интерфейса; незнакомое возвращается как есть. */
export function translateCoreError(message: string, lang: ErrorLang): string {
  if (lang === "ru") return message;
  for (const [ru, en, pt] of CORE_ERRORS) {
    const hit = pattern(ru).exec(message.trim());
    if (hit) return (lang === "en" ? en : pt).replace(/\{(\d)\}/g, (_, i) => hit[Number(i)] ?? "");
  }
  // «degree ∈ [1, 10]»: запись одинакова на всех языках.
  return message.includes("∈") ? LIMITS[lang] + message : message;
}
