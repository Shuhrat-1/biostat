/**
 * Перевод структурированных сообщений ядра (качество данных,
 * предупреждения методов). Ядро отдаёт {code, params, message},
 * здесь code+params превращаются в переведённую строку.
 *
 * Шаблоны с плейсхолдерами {name}. Если код неизвестен — показываем
 * message (русский фолбэк из ядра).
 */

import { useLang, type Lang } from "./i18n";

export interface CoreMessage {
  code: string;
  message: string;
  params?: Record<string, unknown>;
}

const TEMPLATES: Record<string, Record<Lang, string>> = {
  likely_categorical: {
    ru: `Уникальных значений всего {n_unique} на {n_present} строк — возможно, это закодированная категория. Смените тип, если нужны группы.`,
    en: `Only {n_unique} unique values across {n_present} rows — this may be an encoded category. Change the type if you need groups.`,
    pt: `Apenas {n_unique} valores únicos em {n_present} linhas — pode ser uma categoria codificada. Altere o tipo se precisar de grupos.`,
  },
  ammi_no_interaction: {
    ru: `Взаимодействия сорт × среда нет (все остатки равны нулю) — раскладывать нечего; достаточно двухфакторного анализа.`,
    en: `There is no genotype × environment interaction (all residuals are zero) — nothing to decompose; a two-way analysis is enough.`,
    pt: `Não há interação genótipo × ambiente (todos os resíduos são zero) — nada a decompor; basta uma análise de dois fatores.`,
  },
  ammi_no_reps: {
    ru: `Повторностей нет — F для компонент IPCA не строится; SS и доли — по средним ячеек.`,
    en: `No replicates — no F for the IPCA components; SS and shares come from cell means.`,
    pt: `Sem repetições — sem F para as componentes IPCA; SS e pesos vêm das médias das células.`,
  },
  ammi_unequal_reps: {
    ru: `Число повторностей в ячейках разное — F для IPCA не строится, разложение — по средним ячеек.`,
    en: `Replicate numbers differ between cells — no F for IPCA; the decomposition uses cell means.`,
    pt: `O número de repetições difere entre células — sem F para IPCA; a decomposição usa as médias das células.`,
  },
  ammi_tests_differ: {
    ru: `Значимых компонент по Голлобу {gollob}, по F Корнелиуса {cornelius} — модель берёт {k} (тест Корнелиуса консервативнее).`,
    en: `Significant components: {gollob} by Gollob, {cornelius} by Cornelius F — the model uses {k} (the Cornelius test is more conservative).`,
    pt: `Componentes significativas: {gollob} por Gollob, {cornelius} pelo F de Cornelius — o modelo usa {k} (o teste de Cornelius é mais conservador).`,
  },
  ammi_winners_differ: {
    ru: `Победитель по модели AMMI-{k} и по таблице средних различается в средах: {environments}.`,
    en: `The AMMI-{k} winner and the table winner differ in: {environments}.`,
    pt: `O vencedor pelo modelo AMMI-{k} e pela tabela difere em: {environments}.`,
  },
  gge_unequal_reps: {
    ru: `Число повторностей в ячейках сорт × среда разное — ANOVA не строится, биплот построен по средним ячеек.`,
    en: `Replicate numbers differ between genotype × environment cells — no ANOVA; the biplot uses cell means.`,
    pt: `O número de repetições difere entre células genótipo × ambiente — sem ANOVA; o biplot usa as médias das células.`,
  },
  gge_low_fit: {
    ru: `PC1 + PC2 объясняют {pct}% G + GE — биплот передаёт таблицу приблизительно, сверяйте выводы с таблицей средних.`,
    en: `PC1 + PC2 explain {pct}% of G + GE — the biplot approximates the table; check conclusions against the table of means.`,
    pt: `PC1 + PC2 explicam {pct}% de G + GE — o biplot aproxima a tabela; confirme as conclusões na tabela de médias.`,
  },
  gge_winners_differ: {
    ru: `Победитель по биплоту и по таблице средних различается в средах: {environments} — биплот (две компоненты) их не различает; решающее слово за таблицей.`,
    en: `The biplot winner and the table winner differ in: {environments} — two components do not separate them; the table has the final word.`,
    pt: `O vencedor no biplot e na tabela difere em: {environments} — duas componentes não os distinguem; a tabela tem a palavra final.`,
  },
  likely_id: {
    ru: `Почти все значения уникальны ({n_unique} из {n_present}) — возможно, это идентификатор. Смените тип на ID, чтобы исключить из расчётов.`,
    en: `Almost all values are unique ({n_unique} of {n_present}) — this may be an identifier. Change the type to ID to exclude it from analyses.`,
    pt: `Quase todos os valores são únicos ({n_unique} de {n_present}) — pode ser um identificador. Altere o tipo para ID para o excluir das análises.`,
  },
  id_not_unique: {
    ru: `ID не уникален: {n_duplicates} повторяющихся значений (примеры: {examples}). Проверьте целостность данных.`,
    en: `ID is not unique: {n_duplicates} repeated values (examples: {examples}). Check data integrity.`,
    pt: `O ID não é único: {n_duplicates} valores repetidos (exemplos: {examples}). Verifique a integridade dos dados.`,
  },
  numeric_intruders: {
    ru: `В числовой колонке {n_bad} нечисловых значений (строка: значение — {cells})`,
    en: `The numeric column has {n_bad} non-numeric values (row: value — {cells})`,
    pt: `A coluna numérica tem {n_bad} valores não numéricos (linha: valor — {cells})`,
  },
  leverage_one: {
    ru: `Наблюдений, через которые модель проходит точно: {n} (одно в группе или единственное с таким x). Их остаток всегда 0, выброс по нему не виден.`,
    en: `Observations the model passes through exactly: {n} (the only one in its group or at that x). Their residual is always 0, so an outlier there cannot be seen.`,
    pt: `Observações pelas quais o modelo passa exatamente: {n} (única no grupo ou com esse x). O resíduo é sempre 0, pelo que um valor atípico aí não se vê.`,
  },
  other_decimal_mark: {
    ru: `Ячеек с другим десятичным знаком: {n} ({example}), а в файле знак «{decimal}». Как числа они не прочитаны: исправьте их в файле.`,
    en: `Cells with another decimal mark: {n} ({example}), while the file uses “{decimal}”. They were not read as numbers: fix them in the file.`,
    pt: `Células com outro separador decimal: {n} ({example}), mas o ficheiro usa «{decimal}». Não foram lidas como números: corrija-as no ficheiro.`,
  },
  dot_as_thousands: {
    ru: `Точка прочитана как разделитель тысяч: {example} = {read} (ячеек: {n}). Если это десятичная точка, замените её запятой.`,
    en: `The dot was read as a thousands separator: {example} = {read} (cells: {n}). If it is a decimal point, replace it with a comma.`,
    pt: `O ponto foi lido como separador de milhares: {example} = {read} (células: {n}). Se for um ponto decimal, substitua-o por uma vírgula.`,
  },
  labels_differ_by_case: {
    ru: `Метки различаются только регистром: {labels}. В расчётах это разные группы.`,
    en: `Labels differ only by letter case: {labels}. They are treated as different groups.`,
    pt: `Os rótulos diferem apenas em maiúsculas e minúsculas: {labels}. São tratados como grupos diferentes.`,
  },
  mixed_date_formats: {
    ru: `Смешаны форматы дат в одной колонке: {formats}. Типичный дефект экспорта из Excel.`,
    en: `Mixed date formats in one column: {formats}. A typical Excel export defect.`,
    pt: `Formatos de data misturados numa coluna: {formats}. Um defeito típico da exportação do Excel.`,
  },
  ambiguous_slash_date: {
    ru: `Формат со слэшем неоднозначен: 03/04/2020 — это 3 апреля или 4 марта? Проверьте порядок дня и месяца.`,
    en: `Slash date format is ambiguous: is 03/04/2020 April 3 or March 4? Check the day/month order.`,
    pt: `O formato de data com barras é ambíguo: 03/04/2020 é 3 de abril ou 4 de março? Verifique a ordem dia/mês.`,
  },
  mixed_types: {
    ru: `Смешанные типы: {numeric_pct}% значений числовые. Возможно, колонка должна быть числовой. Нечисловые ячейки (строка: значение): {cells}.`,
    en: `Mixed types: {numeric_pct}% of values are numeric. The column might be meant as numeric. Non-numeric cells (row: value): {cells}.`,
    pt: `Tipos misturados: {numeric_pct}% dos valores são numéricos. A coluna pode ser suposta numérica. Células não numéricas (linha: valor): {cells}.`,
  },
  missing_high: {
    ru: `Более половины значений пропущено ({missing_pct}%)`,
    en: `More than half the values are missing ({missing_pct}%)`,
    pt: `Mais de metade dos valores estão em falta ({missing_pct}%)`,
  },
  missing_notable: {
    ru: `Заметная доля пропусков: {missing_pct}%`,
    en: `Notable share of missing values: {missing_pct}%`,
    pt: `Proporção notável de valores em falta: {missing_pct}%`,
  },
  empty_column: {
    ru: `Колонка пуста`,
    en: `Column is empty`,
    pt: `A coluna está vazia`,
  },
  normality_violated: {
    ru: `Тест Шапиро–Уилка отклонил нормальность (p = {p}). Рассмотрите трансформацию или непараметрический аналог.`,
    en: `The Shapiro–Wilk test rejected normality (p = {p}). Consider a transformation or a nonparametric method.`,
    pt: `O teste de Shapiro–Wilk rejeitou a normalidade (p = {p}). Considere uma transformação ou um método não paramétrico.`,
  },
  residuals_not_normal: {
    ru: `Остатки отклоняются от нормальности (Шапиро–Уилк p = {p}): перестановочный тест сохраняет F и средние; при правой асимметрии — трансформация. Краскел–Уоллис — для баллов и рангов.`,
    en: `The residuals depart from normality (Shapiro–Wilk p = {p}): the permutation test keeps F and the means; with right skew, use a transformation. Kruskal–Wallis is for scores and ranks.`,
    pt: `Os resíduos afastam-se da normalidade (Shapiro–Wilk p = {p}): o teste de permutação mantém o F e as médias; com assimetria à direita, use uma transformação. O Kruskal–Wallis é para pontuações e postos.`,
  },
  unequal_variance: {
    ru: `SD групп различаются в {sd_ratio} раза: рассмотри вариант Уэлча (параметр «Вариант»).`,
    en: `Group SDs differ {sd_ratio}-fold: consider the Welch variant ("Variant" parameter).`,
    pt: `Os DP dos grupos diferem {sd_ratio} vezes: considere a variante de Welch (parâmetro «Variante»).`,
  },
  unequal_variance_unbalanced: {
    ru: `SD различаются в {sd_ratio} раза при неравных n (в {n_ratio} раза); большая SD — в большей группе, P Стьюдента завышен (консервативен): рассмотри вариант Уэлча (параметр «Вариант»).`,
    en: `SDs differ {sd_ratio}-fold with unequal n ({n_ratio}-fold); the larger SD is in the larger group, so Student's P is too large (conservative): consider the Welch variant ("Variant" parameter).`,
    pt: `Os DP diferem {sd_ratio} vezes com n desiguais ({n_ratio} vezes); o DP maior está no grupo maior, o P de Student fica sobrestimado (conservador): considere a variante de Welch (parâmetro «Variante»).`,
  },
  unequal_variance_liberal: {
    ru: `SD различаются в {sd_ratio} раза при неравных n (в {n_ratio} раза); большая SD — в меньшей группе, P Стьюдента занижен: рассмотри вариант Уэлча (параметр «Вариант»).`,
    en: `SDs differ {sd_ratio}-fold with unequal n ({n_ratio}-fold); the larger SD is in the smaller group, so Student's P is too small: consider the Welch variant ("Variant" parameter).`,
    pt: `Os DP diferem {sd_ratio} vezes com n desiguais ({n_ratio} vezes); o DP maior está no grupo menor, o P de Student fica subestimado: considere a variante de Welch (parâmetro «Variante»).`,
  },
  unequal_variance_small_n: {
    ru: `SD групп различаются в {sd_ratio} раза, но в меньшей группе всего {n_min} наблюдений: по таким выборкам о дисперсиях судить нельзя.`,
    en: `Group SDs differ {sd_ratio}-fold, but the smaller group has only {n_min} observations: samples this small say little about the variances.`,
    pt: `Os DP dos grupos diferem {sd_ratio} vezes, mas o grupo menor tem apenas {n_min} observações: amostras tão pequenas dizem pouco sobre as variâncias.`,
  },
  dunn_pairs: {
    ru: `Попарные сравнения — тест Данна: разность средних рангов (вторая − первая), z и P с поправкой на число пар (как выбрано в форме); буквы — по поправленным P.`,
    en: `Pairwise comparisons use Dunn's test: difference of mean ranks (second − first), z and P adjusted for the number of pairs (as chosen in the form); letters follow the adjusted P.`,
    pt: `As comparações par a par usam o teste de Dunn: diferença das ordens médias (segunda − primeira), z e P corrigido para o número de pares (como escolhido no formulário); as letras seguem os P corrigidos.`,
  },
  games_howell_pairs: {
    ru: `Попарные сравнения — по Геймсу–Хауэллу: у каждой пары свои дисперсии и df (общей MS_within нет), P поправлены на число пар.`,
    en: `Pairwise comparisons use the Games–Howell procedure: each pair has its own variances and df (no common MS_within); P values are adjusted for the number of pairs.`,
    pt: `As comparações par a par usam o procedimento de Games–Howell: cada par tem as suas variâncias e gl (sem MS_within comum); os valores P são ajustados ao número de pares.`,
  },
  variance_heterogeneity: {
    ru: `Дисперсии групп неоднородны (Бартлетт X² = {x2} > {crit}) и не растут со средним: ANOVA Уэлча.`,
    en: `Group variances are heterogeneous (Bartlett X² = {x2} > {crit}) and do not grow with the mean: Welch's ANOVA.`,
    pt: `As variâncias dos grupos são heterogéneas (Bartlett X² = {x2} > {crit}) e não crescem com a média: ANOVA de Welch.`,
  },
  variance_grows_with_mean: {
    ru: `SD групп растут вместе со средними (r = {r} по логарифмам): трансформация отклика (log).`,
    en: `Group SDs grow with the means (r = {r} on the log scale): transform the response (log).`,
    pt: `Os DP dos grupos crescem com as médias (r = {r} na escala log): transforme a resposta (log).`,
  },
  variance_grows_with_mean_three: {
    ru: `SD трёх групп растут вместе со средними (r = {r} по логарифмам), но по трём группам такая связь часто случайна: трансформация отклика (log) — под вопросом.`,
    en: `The SDs of the three groups grow with the means (r = {r} on the log scale), but with three groups such a link often arises by chance: a log transformation is questionable.`,
    pt: `Os DP dos três grupos crescem com as médias (r = {r} na escala log), mas com três grupos tal relação surge muitas vezes por acaso: a transformação log é discutível.`,
  },
  variance_two_groups: {
    ru: `SD двух групп различаются в {sd_ratio} раза: сравните их t-тестом в варианте Уэлча.`,
    en: `The SDs of the two groups differ {sd_ratio}-fold: compare them with the Welch variant of the t-test.`,
    pt: `Os DP dos dois grupos diferem {sd_ratio} vezes: compare-os com a variante de Welch do teste t.`,
  },
  autocorrelation: {
    ru: `Возможна автокорреляция остатков (Дарбин-Уотсон далёк от 2). Проверьте порядок наблюдений.`,
    en: `Residual autocorrelation is possible (Durbin-Watson far from 2). Check the observation order.`,
    pt: `É possível autocorrelação dos resíduos (Durbin-Watson longe de 2). Verifique a ordem das observações.`,
  },
  missing_dropped: {
    ru: `Строки с пропусками не вошли в расчёт: {n} (пропуски по колонкам: {detail}).`,
    en: `Rows with missing values were left out of the calculation: {n} (missing by column: {detail}).`,
    pt: `Linhas com valores em falta ficaram fora do cálculo: {n} (em falta por coluna: {detail}).`,
  },
  column_empty: {
    ru: `В колонке «{column}» нет значений.`,
    en: `Column “{column}” has no values.`,
    pt: `A coluna «{column}» não tem valores.`,
  },
  too_few_complete_rows: {
    ru: `Строк без пропусков во всех выбранных колонках: {n}. Для расчёта этого мало.`,
    en: `Rows without missing values in all chosen columns: {n}. That is too few for the calculation.`,
    pt: `Linhas sem valores em falta em todas as colunas escolhidas: {n}. É pouco para o cálculo.`,
  },
  column_constant: {
    ru: `В колонке «{column}» во всех строках одно и то же значение: сравнивать нечего.`,
    en: `Column “{column}” has the same value in every row: there is nothing to compare.`,
    pt: `A coluna «{column}» tem o mesmo valor em todas as linhas: não há nada para comparar.`,
  },
  column_all_different: {
    ru: `В колонке «{column}» у каждой строки своё значение: это номера или измерения, а не группы.`,
    en: `Every row has its own value in column “{column}”: these are numbers or measurements, not groups.`,
    pt: `Na coluna «{column}» cada linha tem um valor próprio: são números ou medições, não grupos.`,
  },
  too_many_levels: {
    ru: `В колонке «{column}» {levels} разных значений, метод рассчитан не больше чем на {max}. Проверьте, что выбраны группы, а не номера или измерения.`,
    en: `Column “{column}” has {levels} different values, and this method handles at most {max}. Check that you chose groups, not numbers or measurements.`,
    pt: `A coluna «{column}» tem {levels} valores diferentes e este método aceita no máximo {max}. Verifique se escolheu grupos, e não números ou medições.`,
  },
  columns_nested: {
    ru: `Значение в колонке «{inner}» полностью определяется колонкой «{outer}»: их влияние не разделить. Оставьте одну из них.`,
    en: `The value in column “{inner}” is fully determined by column “{outer}”: their effects cannot be separated. Keep only one of them.`,
    pt: `O valor da coluna «{inner}» é totalmente determinado pela coluna «{outer}»: os seus efeitos não se podem separar. Deixe só uma delas.`,
  },
  calc_failed: {
    ru: `Расчёт на этих данных не удался ({detail}). Проверьте выбранные колонки: повторы, пропуски, одинаковые значения.`,
    en: `The calculation failed on these data ({detail}). Check the chosen columns: replicates, missing values, identical values.`,
    pt: `O cálculo falhou com estes dados ({detail}). Verifique as colunas escolhidas: repetições, valores em falta, valores iguais.`,
  },
  model_saturated: {
    ru: `В модели не меньше {p} параметров на {n} строк: ошибку оценить не по чему. Проверьте, не выбрана ли фактором колонка с номерами или датами.`,
    en: `The model has at least {p} parameters for {n} rows, so the error cannot be estimated. Check whether a column of numbers or dates was chosen as a factor.`,
    pt: `O modelo tem pelo menos {p} parâmetros para {n} linhas, pelo que o erro não pode ser estimado. Verifique se não escolheu como fator uma coluna de números ou datas.`,
  },
  no_variation: {
    ru: `Значения не варьируют (все одинаковы или все разности равны нулю) — анализировать нечего.`,
    en: `The values do not vary (all are equal, or all differences are zero) — there is nothing to analyze.`,
    pt: `Os valores não variam (são todos iguais ou todas as diferenças são zero) — não há nada para analisar.`,
  },
  columns_no_variation: {
    ru: `Колонка не варьирует: {columns} — асимметрия и эксцесс не определены.`,
    en: `Column does not vary: {columns} — skewness and kurtosis are undefined.`,
    pt: `A coluna não varia: {columns} — a assimetria e a curtose ficam indefinidas.`,
  },
  kruskal_small_groups: {
    ru: `P получено по χ²-приближению, а группы малы (в наименьшей — {n_min}, нужно ≥ {need}): значение приблизительное.`,
    en: `P comes from the χ² approximation, but the groups are small (the smallest has {n_min}, ≥ {need} needed): the value is approximate.`,
    pt: `P vem da aproximação do χ², mas os grupos são pequenos (o menor tem {n_min}, são precisos ≥ {need}): o valor é aproximado.`,
  },
  single_observation_group: {
    ru: `В группе одно наблюдение ({groups}): её среднее не оценивает разброс, остаточная дисперсия — по остальным группам.`,
    en: `A group has a single observation ({groups}): its mean tells nothing about spread, so the residual variance comes from the other groups.`,
    pt: `Um grupo tem uma única observação ({groups}): a sua média nada diz sobre a dispersão, e a variância residual vem dos outros grupos.`,
  },
  n_too_small: {
    ru: `Слишком мало наблюдений для этого расчёта.`,
    en: `Too few observations for this calculation.`,
    pt: `Observações insuficientes para este cálculo.`,
  },
  too_few_groups: {
    ru: `Нужно минимум 2 группы.`,
    en: `At least 2 groups are required.`,
    pt: `São necessários pelo menos 2 grupos.`,
  },
  empty: {
    ru: `Нет данных после очистки.`,
    en: `No data after cleaning.`,
    pt: `Sem dados após a limpeza.`,
  },
  empty_group: {
    ru: `Одна из групп пуста.`,
    en: `One of the groups is empty.`,
    pt: `Um dos grupos está vazio.`,
  },
  empty_columns: {
    ru: `Есть колонки без данных.`,
    en: `Some columns have no data.`,
    pt: `Algumas colunas não têm dados.`,
  },
  n_out_of_range: {
    ru: `Число наблюдений вне диапазона применимости теста.`,
    en: `The number of observations is outside the test's valid range.`,
    pt: `O número de observações está fora do intervalo válido do teste.`,
  },
  no_x_variation: {
    ru: `Переменная X не варьирует — наклон регрессии не определён.`,
    en: `The X variable does not vary — the regression slope is undefined.`,
    pt: `A variável X não varia — o declive da regressão é indefinido.`,
  },
  rcbd_duplicate_cells: {
    ru: `Несколько наблюдений на один вариант в блоке. Если это измерения одной делянки (ряды, растения) — выберите анализ с повторными измерениями делянки и укажите колонку делянок.`,
    en: `Several observations per treatment within a block. If these are measurements of one plot (rows, plants), choose the analysis with repeated measurements per plot and select the plot column.`,
    pt: `Várias observações por tratamento dentro de um bloco. Se forem medições da mesma parcela (linhas, plantas), escolha a análise com medições repetidas por parcela e indique a coluna de parcelas.`,
  },
  rcbd_unit_mixed: {
    ru: `В одной делянке встречаются разные варианты — проверьте колонки делянок и вариантов.`,
    en: `One plot contains different treatments — check the plot and treatment columns.`,
    pt: `Uma parcela contém tratamentos diferentes — verifique as colunas de parcelas e de tratamentos.`,
  },
  factorial_unbalanced: {
    ru: `Не все комбинации уровней присутствуют с одинаковой повторностью (в каждом блоке): структура неортогональна, такой анализ здесь не поддерживается.`,
    en: `Not all level combinations are present with equal replication (within each block): the structure is non-orthogonal and is not supported here.`,
    pt: `Nem todas as combinações de níveis estão presentes com igual repetição (em cada bloco): a estrutura não é ortogonal e não é suportada aqui.`,
  },
  factor_one_level: {
    ru: `У одного из факторов меньше 2 уровней.`,
    en: `One of the factors has fewer than 2 levels.`,
    pt: `Um dos fatores tem menos de 2 níveis.`,
  },
  nested_no_members: {
    ru: `Ни в одной группе нет двух членов — вложенный член пуст. Для простого сравнения групп выберите однофакторный ANOVA.`,
    en: `No group has two members, so the nested term is empty. To compare groups only, use one-way ANOVA.`,
    pt: `Nenhum grupo tem dois membros, pelo que o termo hierárquico está vazio. Para comparar apenas grupos, use a ANOVA a um fator.`,
  },
  interaction_borderline: {
    ru: `Взаимодействие {term} исключено из предсказания, но P = {p} близко к порогу: сравните его вклад (доля SS) с главными эффектами и решите, можно ли им пренебречь.`,
    en: `The interaction {term} was dropped from prediction, but P = {p} is close to the threshold: compare its contribution (SS share) with the main effects and decide whether it can be ignored.`,
    pt: `A interação {term} foi excluída da previsão, mas P = {p} está perto do limiar: compare a sua contribuição (fração da SS) com os efeitos principais e decida se pode ser ignorada.`,
  },
  no_significant_terms: {
    ru: `Ни один член модели не значим: предсказание — общее среднее.`,
    en: `No model term is significant: the prediction is the overall mean.`,
    pt: `Nenhum termo do modelo é significativo: a previsão é a média geral.`,
  },
  contrast_invalid: {
    ru: `Контраст задан неверно. Формат: «A + C vs B; A vs C» или «F1=0.5, F2=-0.5»; коэффициенты в сумме 0, уровни — как в данных. В факторном анализе контрасты должны быть ортогональны.`,
    en: `Invalid contrast. Use "A + C vs B; A vs C" or "F1=0.5, F2=-0.5"; coefficients must sum to 0 and levels must match the data. In a factorial analysis the contrasts must be orthogonal.`,
    pt: `Contraste inválido. Use «A + C vs B; A vs C» ou «F1=0.5, F2=-0.5»; os coeficientes devem somar 0 e os níveis devem coincidir com os dados. Na análise fatorial os contrastes devem ser ortogonais.`,
  },
  contrasts_not_orthogonal: {
    ru: `Контрасты неортогональны: их суммы квадратов не складываются, вклад каждого зависит от остальных. Остаток посчитан по совместной подгонке.`,
    en: `The contrasts are not orthogonal: their sums of squares do not add up and each one's contribution depends on the others. The remainder uses the joint fit.`,
    pt: `Os contrastes não são ortogonais: as somas de quadrados não se somam e o contributo de cada um depende dos outros. O resto usa o ajustamento conjunto.`,
  },
  levels_not_numeric: {
    ru: `Для полиномиального тренда уровни фактора должны быть числами (дозы, концентрации).`,
    en: `For a polynomial trend the factor levels must be numbers (doses, concentrations).`,
    pt: `Para uma tendência polinomial os níveis do fator devem ser números (doses, concentrações).`,
  },
  comparison_invalid: {
    ru: `Настройки сравнений несовместимы: Даннету нужен контрольный уровень; Тьюки и aLSD — только двусторонние; односторонняя гипотеза — только против контроля; контроль должен быть уровнем из данных.`,
    en: `Incompatible comparison settings: Dunnett needs a control level; Tukey and aLSD are two-sided only; a one-sided alternative needs a control; the control must be a level in the data.`,
    pt: `Definições de comparação incompatíveis: Dunnett requer um nível de controlo; Tukey e aLSD são apenas bilaterais; a hipótese unilateral requer um controlo; o controlo tem de ser um nível dos dados.`,
  },
  latin_square_invalid: {
    ru: `Не латинский квадрат: нужно одинаковое число рядов, колонок и вариантов, и каждый вариант ровно один раз в каждом ряду и каждой колонке.`,
    en: `Not a Latin square: the numbers of rows, columns and treatments must be equal, with each treatment exactly once in every row and every column.`,
    pt: `Não é um quadrado latino: o número de linhas, colunas e tratamentos deve ser igual, com cada tratamento exatamente uma vez em cada linha e coluna.`,
  },
  split_plot_no_units: {
    ru: `Для расщеплённых делянок укажите колонку блоков или колонку целых делянок.`,
    en: `For a split-plot analysis select the block column or the whole-plot column.`,
    pt: `Para parcelas subdivididas indique a coluna de blocos ou a coluna de parcelas principais.`,
  },
  split_plot_invalid: {
    ru: `Не стандартные расщеплённые делянки: в целой делянке должен быть один уровень A и каждый уровень B ровно один раз; у всех уровней A — одинаковое число целых делянок.`,
    en: `Not a standard split-plot: each whole plot must have one level of A and every level of B exactly once; all levels of A need the same number of whole plots.`,
    pt: `Não é um split-plot padrão: cada parcela principal deve ter um nível de A e cada nível de B exatamente uma vez; todos os níveis de A precisam do mesmo número de parcelas principais.`,
  },
  augmented_few_checks: {
    ru: `Нужны хотя бы два стандарта, которые есть в каждом блоке (и хотя бы два блока): ошибка опыта оценивается только по ним.`,
    en: `At least two checks present in every block (and at least two blocks) are needed: the experimental error is estimated from them alone.`,
    pt: `São precisas pelo menos duas testemunhas presentes em todos os blocos (e pelo menos dois blocos): o erro experimental é estimado só por elas.`,
  },
  augmented_no_new: {
    ru: `Нет новых сортов — вариантов ровно с одной делянкой: это обычный RCBD.`,
    en: `There are no new entries — treatments with exactly one plot: this is an ordinary RCBD.`,
    pt: `Não há novas entradas — tratamentos com exatamente uma parcela: é um RCBD comum.`,
  },
  augmented_partial: {
    ru: `Сорта не в каждом блоке, но и не на одной делянке: {names}. Такой план анализирует смешанная модель.`,
    en: `Entries that are neither in every block nor on a single plot: {names}. Such a design is analyzed by the mixed model.`,
    pt: `Entradas que não estão em todos os blocos nem numa só parcela: {names}. Este plano analisa-se com o modelo misto.`,
  },
  augmented_unequal_checks: {
    ru: `У стандартов разное число делянок в блоках: такой план анализирует смешанная модель.`,
    en: `The checks have different numbers of plots per block: such a design is analyzed by the mixed model.`,
    pt: `As testemunhas têm números diferentes de parcelas por bloco: este plano analisa-se com o modelo misto.`,
  },
  augmented_few_df: {
    ru: `У ошибки только {df} df: она оценена лишь по стандартам, сравнения грубы. Добавьте блоки или стандарты.`,
    en: `The error has only {df} df: it is estimated from the checks alone, so comparisons are rough. Add blocks or checks.`,
    pt: `O erro tem só {df} gl: é estimado apenas pelas testemunhas, as comparações são grosseiras. Acrescente blocos ou testemunhas.`,
  },
  augmented_control_default: {
    ru: `Новые сорта сравниваются со стандартом «{control}» — у него наибольшее среднее; другой стандарт задаётся в параметрах.`,
    en: `New entries are compared with the check “{control}”, which has the highest mean; another check can be set in the parameters.`,
    pt: `As novas entradas comparam-se com a testemunha «{control}», que tem a maior média; outra testemunha define-se nos parâmetros.`,
  },
  augmented_few_new: {
    ru: `Новых сортов меньше трёх: σ²g и BLUP не считаются.`,
    en: `Fewer than three new entries: σ²g and BLUPs are not computed.`,
    pt: `Menos de três novas entradas: σ²g e BLUP não são calculados.`,
  },
  augmented_no_variance: {
    ru: `Оценка σ²g новых сортов не больше нуля: различий между ними не видно, BLUP не считаются — ранги по скорректированным средним.`,
    en: `The estimate of σ²g for new entries is not above zero: no differences between them are visible, BLUPs are not computed — ranks use the adjusted means.`,
    pt: `A estimativa de σ²g das novas entradas não é maior do que zero: não se veem diferenças entre elas, os BLUP não são calculados — as posições usam as médias ajustadas.`,
  },
  path_few_variables: {
    ru: `Нужно хотя бы два признака-причины: у одного прямой эффект равен корреляции.`,
    en: `At least two causal traits are needed: with one, the direct effect equals the correlation.`,
    pt: `São precisos pelo menos dois caracteres causais: com um só, o efeito direto é igual à correlação.`,
  },
  path_few_rows: {
    ru: `Наблюдений {n} на {p} признаков: нужно хотя бы {need}. При расчёте по средним наблюдение — это сорт.`,
    en: `{n} observations for {p} traits: at least {need} are needed. With means, an observation is a genotype.`,
    pt: `{n} observações para {p} caracteres: são precisas pelo menos {need}. Com médias, uma observação é um genótipo.`,
  },
  path_constant: {
    ru: `Постоянные колонки: {columns}. Корреляция с ними не определена — уберите их.`,
    en: `Constant columns: {columns}. Their correlation is undefined — remove them.`,
    pt: `Colunas constantes: {columns}. A correlação com elas não está definida — retire-as.`,
  },
  path_means: {
    ru: `Расчёт по средним сортов: {g} сортов из {n} строк.`,
    en: `Computed on genotype means: {g} genotypes from {n} rows.`,
    pt: `Cálculo com médias dos genótipos: {g} genótipos de {n} linhas.`,
  },
  path_collinear: {
    ru: `Признаки сильно коррелируют между собой (VIF > 10: {names}; число обусловленности {cn}). Прямые эффекты неустойчивы: уберите один из похожих признаков.`,
    en: `The traits are strongly correlated with each other (VIF > 10: {names}; condition number {cn}). The direct effects are unstable: remove one of the similar traits.`,
    pt: `Os caracteres estão fortemente correlacionados entre si (VIF > 10: {names}; número de condição {cn}). Os efeitos diretos são instáveis: retire um dos caracteres parecidos.`,
  },
  path_collinear_severe: {
    ru: `Сильная коллинеарность (VIF > 10: {names}; число обусловленности {cn}). Прямые эффекты толковать нельзя: большие значения разных знаков гасят друг друга. Уберите один из похожих признаков.`,
    en: `Severe collinearity (VIF > 10: {names}; condition number {cn}). The direct effects cannot be interpreted: large values of opposite sign cancel each other. Remove one of the similar traits.`,
    pt: `Colinearidade severa (VIF > 10: {names}; número de condição {cn}). Os efeitos diretos não se podem interpretar: valores grandes de sinais opostos anulam-se. Retire um dos caracteres parecidos.`,
  },
  path_suppression: {
    ru: `Знак прямого эффекта противоположен корреляции: {names}. Корреляцию создают косвенные пути — через другие признаки.`,
    en: `The direct effect has the opposite sign to the correlation: {names}. The correlation comes from the indirect paths, through other traits.`,
    pt: `O efeito direto tem sinal oposto ao da correlação: {names}. A correlação vem dos caminhos indiretos, por outros caracteres.`,
  },
  survival_no_data: {
    ru: `Нужно хотя бы две строки со временем и признаком события.`,
    en: `At least two rows with a time and an event indicator are needed.`,
    pt: `São precisas pelo menos duas linhas com tempo e indicador de evento.`,
  },
  survival_negative_time: {
    ru: `Время до события не может быть отрицательным.`,
    en: `The time to an event cannot be negative.`,
    pt: `O tempo até ao evento não pode ser negativo.`,
  },
  survival_no_events: {
    ru: `Ни одного события: оценивать нечего. Проверьте, какое значение означает событие.`,
    en: `Not a single event: there is nothing to estimate. Check which value means the event.`,
    pt: `Nenhum evento: não há nada para estimar. Verifique que valor significa o evento.`,
  },
  survival_event_levels: {
    ru: `В колонке события {k} значений ({levels}), а нужно два: событие случилось или нет.`,
    en: `The event column has {k} values ({levels}), but two are needed: the event happened or not.`,
    pt: `A coluna do evento tem {k} valores ({levels}), mas são precisos dois: o evento aconteceu ou não.`,
  },
  survival_event_unknown: {
    ru: `По значениям {levels} не понять, какое из них — событие: укажите его в параметрах.`,
    en: `The values {levels} do not show which one is the event: set it in the parameters.`,
    pt: `Os valores {levels} não mostram qual é o evento: indique-o nos parâmetros.`,
  },
  survival_event_value: {
    ru: `Событием считается «{event}», отсутствием события (цензурой) — «{other}». Если наоборот, задайте значение события в параметрах.`,
    en: `“{event}” is taken as the event and “{other}” as no event (censoring). If it is the other way round, set the event value in the parameters.`,
    pt: `«{event}» é tomado como evento e «{other}» como ausência de evento (censura). Se for ao contrário, indique o valor do evento nos parâmetros.`,
  },
  survival_few_expected: {
    ru: `Ожидаемых событий меньше {min}: {groups}. P по χ² приближённый, вывод делайте осторожно.`,
    en: `Fewer than {min} expected events: {groups}. The χ² P is approximate, so be careful with the conclusion.`,
    pt: `Menos de {min} eventos esperados: {groups}. O P de χ² é aproximado, tire conclusões com cuidado.`,
  },
  survival_no_comparison: {
    ru: `Сравнить кривые нельзя: объекты разных групп не были под наблюдением одновременно с событиями.`,
    en: `The curves cannot be compared: units of different groups were not under observation together when events happened.`,
    pt: `As curvas não se podem comparar: as unidades de grupos diferentes não estavam em observação ao mesmo tempo que os eventos.`,
  },
  cox_no_terms: {
    ru: `Выберите колонку групп или хотя бы одну числовую переменную: модели не из чего строиться.`,
    en: `Choose a group column or at least one numeric variable: the model has nothing to work with.`,
    pt: `Escolha uma coluna de grupos ou pelo menos uma variável numérica: o modelo não tem com que trabalhar.`,
  },
  cox_one_group: {
    ru: `В колонке групп одна группа: сравнивать нечего.`,
    en: `The group column has one group: there is nothing to compare.`,
    pt: `A coluna de grupos tem um só grupo: não há nada para comparar.`,
  },
  cox_constant: {
    ru: `Постоянные колонки: {columns}. Их влияние оценить нельзя — уберите их.`,
    en: `Constant columns: {columns}. Their effect cannot be estimated — remove them.`,
    pt: `Colunas constantes: {columns}. O seu efeito não se pode estimar — retire-as.`,
  },
  estimate_unbounded: {
    ru: `Во всех повторах доля 0 или 100 % (или счёт 0): {terms}. На шкале модели различие с другими уровнями бесконечно, поэтому разности, SE и ДИ этих строк не показаны. Тест Вальда здесь не работает: он дал бы P ≈ 1 даже при полном различии. P таких пар посчитан по отношению правдоподобия. Прочерк вместо P значит, что проверить нечего: в обоих средних есть группы из одних нулей (или одних успехов). По той же причине прочерк стоит у средних, которые усреднены по таким группам вместе с другими, и нет общей кривой по ковариате.`,
    en: `The proportion is 0 or 100% (or the count is 0) in all replicates: {terms}. On the model scale the difference from other levels is infinite, so differences, SE and CI are not shown for these rows. The Wald test does not work here: it would give P ≈ 1 even for a complete difference. P for these pairs comes from the likelihood ratio. A dash instead of P means there is nothing to test: both means include groups of all zeros (or all successes). For the same reason there is a dash for means averaged over such groups together with others, and no overall curve for the covariate.`,
    pt: `A proporção é 0 ou 100 % (ou a contagem é 0) em todas as repetições: {terms}. Na escala do modelo a diferença em relação aos outros níveis é infinita, por isso as diferenças, o SE e o IC destas linhas não são mostrados. O teste de Wald não funciona aqui: daria P ≈ 1 mesmo com uma diferença completa. O P destes pares vem da razão de verossimilhanças. Um traço em vez de P significa que não há o que testar: ambas as médias incluem grupos só com zeros (ou só com sucessos). Pela mesma razão há um traço nas médias calculadas sobre esses grupos juntamente com outros, e não há curva geral para a covariável.`,
  },
  pair_lr_few: {
    ru: `Мало событий: {pairs}. Если бы различия не было, в группе из одних нулей (или одних успехов) ожидалось бы меньше {min} событий. При таких числах P по отношению правдоподобия занижен: для 0 из 20 против 3 из 20 он равен 0.036, а точный тест Фишера даёт 0.23. P около 0.05 не считайте доказательством; если повторы независимы, проверьте пару точным тестом.`,
    en: `Few events: {pairs}. If there were no difference, fewer than {min} events would be expected in the group of all zeros (or all successes). With such numbers the likelihood-ratio P is too small: for 0 of 20 versus 3 of 20 it is 0.036, while Fisher's exact test gives 0.23. Do not treat P near 0.05 as evidence; if the replicates are independent, check the pair with an exact test.`,
    pt: `Poucos eventos: {pairs}. Se não houvesse diferença, esperar-se-iam menos de {min} eventos no grupo só com zeros (ou só com sucessos). Com estes números o P da razão de verossimilhanças é demasiado pequeno: para 0 em 20 contra 3 em 20 é 0.036, enquanto o teste exato de Fisher dá 0.23. Não tome um P perto de 0.05 como prova; se as repetições forem independentes, verifique o par com um teste exato.`,
  },
  cox_infinite: {
    ru: `Оценка уходит в бесконечность: {terms}. Обычно это значит, что в одной из групп нет ни одного события. HR и ДИ для этих строк не показаны; смотрите тест вклада переменной и кривые Каплана–Мейера.`,
    en: `The estimate runs to infinity: {terms}. Usually this means one of the groups has no events at all. HR and CI are not shown for these rows; use the test of the variable's contribution and the Kaplan–Meier curves.`,
    pt: `A estimativa tende para infinito: {terms}. Em geral significa que um dos grupos não tem nenhum evento. HR e IC não são mostrados nestas linhas; use o teste da contribuição da variável e as curvas de Kaplan–Meier.`,
  },
  cox_few_events: {
    ru: `Событий {events}, коэффициентов {p}: меньше {min} событий на каждый. Оценки могут быть далеки от правды, ДИ неточны: нужно больше событий или меньше переменных.`,
    en: `{events} events for {p} coefficients: fewer than {min} events each. The estimates may be far off and the CIs inaccurate: more events or fewer variables are needed.`,
    pt: `{events} eventos para {p} coeficientes: menos de {min} eventos por cada um. As estimativas podem estar longe da verdade e os IC imprecisos: são precisos mais eventos ou menos variáveis.`,
  },
  cox_nonproportional: {
    ru: `Отношение рисков меняется со временем: {terms}. Одно число HR — лишь среднее по срокам. Если это блок или помеха, сделайте переменную стратой; если это группа — покажите кривые и сравните средние до τ.`,
    en: `The hazard ratio changes over time: {terms}. A single HR is only an average over time. If it is a block or a nuisance, make the variable a stratum; if it is the group, show the curves and compare the means up to τ.`,
    pt: `A razão de riscos muda com o tempo: {terms}. Um só HR é apenas uma média no tempo. Se for um bloco ou um fator de perturbação, faça da variável um estrato; se for o grupo, mostre as curvas e compare as médias até τ.`,
  },
  cox_few_clusters: {
    ru: `Кластеров {g}: при числе меньше {min} робастные SE обычно занижены, а значит, занижены и P. Близкие к порогу результаты не считайте доказанными.`,
    en: `{g} clusters: below {min} the robust SEs are usually too small, and so are the P values. Do not treat results near the threshold as proven.`,
    pt: `{g} conjuntos: abaixo de {min} os SE robustos costumam ser pequenos demais, e os P também. Não tome por provados resultados perto do limiar.`,
  },
  cox_shared_units: {
    ru: `Одни и те же метки чашек (клеток, делянок) встречаются в разных группах: {n}. Они считаются одной чашкой. Если это разные чашки, дайте им разные имена.`,
    en: `The same labels of dishes (cages, plots) occur in different groups: {n}. They are treated as one dish. If they are different dishes, give them different names.`,
    pt: `As mesmas etiquetas de placas (gaiolas, parcelas) aparecem em grupos diferentes: {n}. São tratadas como uma só placa. Se forem placas diferentes, dê-lhes nomes diferentes.`,
  },
  censored_cells: {
    ru: `Значений ниже предела обнаружения: {n} (например, {example}). Не заменяйте их нулём или половиной предела: метод «Группы и регрессия с пределом обнаружения» читает такие ячейки как есть.`,
    en: `Values below the detection limit: {n} (for example {example}). Do not replace them with zero or half the limit: the method “Groups and regression with a detection limit” reads such cells as they are.`,
    pt: `Valores abaixo do limite de deteção: {n} (por exemplo {example}). Não os substitua por zero nem por metade do limite: o método «Grupos e regressão com limite de deteção» lê estas células tal como estão.`,
  },
  censored_no_limit: {
    ru: `Есть значения «не обнаружено» без числа, а предел неизвестен. Задайте предел обнаружения в параметрах.`,
    en: `There are “not detected” values without a number, and the limit is unknown. Set the detection limit in the parameters.`,
    pt: `Há valores «não detetado» sem número e o limite é desconhecido. Indique o limite de deteção nos parâmetros.`,
  },
  censored_unread: {
    ru: `Не удалось прочитать как число: {examples} (ячеек: {n}). Эти строки не вошли в расчёт.`,
    en: `Could not be read as a number: {examples} (cells: {n}). These rows were left out of the calculation.`,
    pt: `Não foi possível ler como número: {examples} (células: {n}). Estas linhas ficaram fora do cálculo.`,
  },
  censored_flag_unknown: {
    ru: `По значениям {levels} не понять, какое из них значит «ниже предела»: укажите его в параметрах.`,
    en: `The values {levels} do not show which one means “below the limit”: set it in the parameters.`,
    pt: `Os valores {levels} não mostram qual significa «abaixo do limite»: indique-o nos parâmetros.`,
  },
  censored_flag_value: {
    ru: `«Ниже предела» — строки, где в колонке признака стоит «{level}». Если наоборот, задайте значение в параметрах.`,
    en: `“Below the limit” are the rows with “{level}” in the flag column. If it is the other way round, set the value in the parameters.`,
    pt: `«Abaixo do limite» são as linhas com «{level}» na coluna do indicador. Se for ao contrário, indique o valor nos parâmetros.`,
  },
  censored_counts: {
    ru: `Ниже предела {k} из {n} значений; пределы: {limits}.`,
    en: `{k} of {n} values are below the limit; limits: {limits}.`,
    pt: `{k} de {n} valores estão abaixo do limite; limites: {limits}.`,
  },
  censored_none: {
    ru: `Значений ниже предела нет: подойдут и обычные методы, например ANOVA.`,
    en: `No values are below the limit: ordinary methods such as ANOVA will do as well.`,
    pt: `Não há valores abaixo do limite: servem também os métodos habituais, como a ANOVA.`,
  },
  censored_dropped: {
    ru: `Не вошло в расчёт строк: {n} (пропуски и нечитаемые ячейки).`,
    en: `Rows left out of the calculation: {n} (missing values and unreadable cells).`,
    pt: `Linhas fora do cálculo: {n} (valores em falta e células ilegíveis).`,
  },
  censored_too_few: {
    ru: `Обнаружено меньше двух разных значений: оценить разброс не по чему.`,
    en: `Fewer than two different values were detected: there is nothing to estimate the spread from.`,
    pt: `Foram detetados menos de dois valores diferentes: não há com que estimar a dispersão.`,
  },
  censored_nonpositive: {
    ru: `Есть значения ≤ 0, а логарифм берётся только от положительных. Если нули — это «не обнаружено», задайте предел обнаружения; если они настоящие, выберите нормальное распределение.`,
    en: `There are values ≤ 0, but the logarithm exists only for positive ones. If the zeros mean “not detected”, set the detection limit; if they are real, choose the normal distribution.`,
    pt: `Há valores ≤ 0, mas o logaritmo só existe para positivos. Se os zeros significam «não detetado», indique o limite de deteção; se são reais, escolha a distribuição normal.`,
  },
  censored_one_group: {
    ru: `В колонке групп одна группа: сравнивать нечего.`,
    en: `The group column has one group: there is nothing to compare.`,
    pt: `A coluna de grupos tem um só grupo: não há nada para comparar.`,
  },
  censored_too_many_terms: {
    ru: `Обнаруженных значений {seen}, а коэффициентов {p}: модель слишком велика для этих данных. Уберите блоки или переменные.`,
    en: `{seen} detected values for {p} coefficients: the model is too large for these data. Remove blocks or variables.`,
    pt: `{seen} valores detetados para {p} coeficientes: o modelo é grande demais para estes dados. Retire blocos ou variáveis.`,
  },
  censored_all_below: {
    ru: `Все значения ниже предела: {groups}. Среднее такой группы неизвестно, известно только, что оно мало; её отношения к другим группам показаны стрелкой.`,
    en: `All values are below the limit: {groups}. The mean of such a group is unknown, only that it is low; its ratios to other groups are shown with an arrow.`,
    pt: `Todos os valores estão abaixo do limite: {groups}. A média deste grupo é desconhecida, só se sabe que é baixa; as suas razões com outros grupos são mostradas com uma seta.`,
  },
  censored_mostly_below: {
    ru: `Ниже предела больше {max}% значений: {groups}. Среднее здесь держится на предположении о распределении, а не на данных. Честнее назвать долю обнаруженных.`,
    en: `More than {max}% of the values are below the limit: {groups}. Here the mean rests on the assumed distribution, not on the data. It is more honest to report the share of detected values.`,
    pt: `Mais de {max}% dos valores estão abaixo do limite: {groups}. Aqui a média assenta na distribuição suposta, e não nos dados. É mais honesto indicar a proporção de valores detetados.`,
  },
  censored_small: {
    ru: `Данных мало: n минус число коэффициентов = {df}, меньше {min}. Метод рассчитан на большие выборки, здесь P немного меньше верных, а ДИ немного уже.`,
    en: `Few data: n minus the number of coefficients = {df}, below {min}. The method is meant for large samples; here the P values are slightly too small and the CIs slightly too narrow.`,
    pt: `Poucos dados: n menos o número de coeficientes = {df}, abaixo de {min}. O método destina-se a amostras grandes; aqui os P são um pouco pequenos demais e os IC um pouco estreitos demais.`,
  },
  censored_unequal_spread: {
    ru: `Разброс в группах разный, а модель считает его одинаковым. Сравнения групп с малым и большим разбросом неточны.`,
    en: `The spread differs between the groups, but the model assumes it is equal. Comparisons between groups with small and large spread are inaccurate.`,
    pt: `A dispersão difere entre os grupos, mas o modelo supõe-na igual. As comparações entre grupos com dispersão pequena e grande são imprecisas.`,
  },
  censored_none_detected: {
    ru: `Ни одного обнаруженного значения: известны только пределы, оценивать нечего.`,
    en: `Not a single detected value: only the limits are known, there is nothing to estimate.`,
    pt: `Nenhum valor detetado: só se conhecem os limites, não há nada para estimar.`,
  },
  censored_no_comparison: {
    ru: `Сравнить группы нельзя: пределы и обнаруженные значения разных групп не пересекаются.`,
    en: `The groups cannot be compared: the limits and the detected values of different groups do not overlap.`,
    pt: `Os grupos não se podem comparar: os limites e os valores detetados de grupos diferentes não se sobrepõem.`,
  },
  censored_few_expected: {
    ru: `Ожидаемых обнаруженных значений меньше {min}: {groups}. P по χ² приближённый, вывод делайте осторожно.`,
    en: `Fewer than {min} expected detected values: {groups}. The χ² P is approximate, so be careful with the conclusion.`,
    pt: `Menos de {min} valores detetados esperados: {groups}. O P de χ² é aproximado, tire conclusões com cuidado.`,
  },
  censored_median_hidden: {
    ru: `Медиана ниже предела обнаружения ({groups}): больше половины проб не обнаружены. В отчёте так и пишите.`,
    en: `The median is below the detection limit ({groups}): more than half of the samples were not detected. Report it just like that.`,
    pt: `A mediana está abaixo do limite de deteção ({groups}): mais de metade das amostras não foi detetada. Indique-o assim no relatório.`,
  },
  serial_row_order: {
    ru: `Колонка времени не назначена: порядок взят по строкам файла. Если строки переставлены, результат неверен.`,
    en: `No time column is assigned: the order of the rows in the file is used. If the rows were rearranged, the result is wrong.`,
    pt: `Nenhuma coluna de tempo atribuída: usa-se a ordem das linhas do ficheiro. Se as linhas foram trocadas, o resultado está errado.`,
  },
  serial_same_time: {
    ru: `В один момент времени приходится несколько наблюдений одного ряда: {n}. Назначьте колонку ряда (станция, делянка, растение) или усредните повторы.`,
    en: `Several observations of one series fall on the same time: {n}. Assign the series column (station, plot, plant) or average the replicates.`,
    pt: `Várias observações da mesma série caem no mesmo momento: {n}. Atribua a coluna da série (estação, parcela, planta) ou calcule a média das repetições.`,
  },
  serial_too_short: {
    ru: `Наблюдений {n}, коэффициентов {p}: ряд слишком короткий, чтобы оценить ещё и ρ.`,
    en: `{n} observations for {p} coefficients: the series is too short to estimate ρ as well.`,
    pt: `{n} observações para {p} coeficientes: a série é curta demais para estimar também ρ.`,
  },
  serial_no_error: {
    ru: `Модель проходит через все точки: ошибки нет, оценивать нечего.`,
    en: `The model passes through every point: there is no error to estimate.`,
    pt: `O modelo passa por todos os pontos: não há erro para estimar.`,
  },
  serial_no_pairs: {
    ru: `В каждом ряду одно наблюдение: соседей нет, автокорреляцию не оценить. Проверьте колонку ряда.`,
    en: `Each series has one observation: there are no neighbors and autocorrelation cannot be estimated. Check the series column.`,
    pt: `Cada série tem uma só observação: não há vizinhos e a autocorrelação não se pode estimar. Verifique a coluna da série.`,
  },
  serial_short: {
    ru: `Наблюдений {n}, меньше {min}: по такому короткому ряду ρ почти не оценить. Вывод о связи соседей ненадёжен.`,
    en: `{n} observations, fewer than {min}: ρ can hardly be estimated from such a short series. The conclusion about neighbors is unreliable.`,
    pt: `{n} observações, menos de {min}: numa série tão curta ρ quase não se pode estimar. A conclusão sobre os vizinhos não é fiável.`,
  },
  serial_uneven: {
    ru: `Промежутки времени неравные. Модель непрерывная: ρ относится к наименьшему промежутку, а с расстоянием связь слабеет.`,
    en: `The time gaps are unequal. The model is continuous: ρ refers to the smallest gap, and the correlation fades with distance.`,
    pt: `Os intervalos de tempo são desiguais. O modelo é contínuo: ρ refere-se ao menor intervalo e a correlação enfraquece com a distância.`,
  },
  serial_near_one: {
    ru: `ρ = {rho}, почти 1: ряд ведёт себя как случайное блуждание. Тренд от такого блуждания не отличить, выводу о тренде не доверяйте.`,
    en: `ρ = {rho}, almost 1: the series behaves like a random walk. A trend cannot be told from such a walk, so do not trust the conclusion about it.`,
    pt: `ρ = {rho}, quase 1: a série comporta-se como um passeio aleatório. Uma tendência não se distingue desse passeio, por isso não confie na conclusão sobre ela.`,
  },
  serial_effective: {
    ru: `Из-за автокорреляции ряд равноценен примерно {n} независимым наблюдениям, меньше {min}. P здесь немного занижены: близкие к порогу результаты не считайте доказанными.`,
    en: `Because of autocorrelation the series is worth about {n} independent observations, fewer than {min}. The P values are slightly too small here: do not treat results near the threshold as proven.`,
    pt: `Devido à autocorrelação, a série vale cerca de {n} observações independentes, menos de {min}. Aqui os P são um pouco pequenos demais: não tome por provados resultados perto do limiar.`,
  },
  serial_not_found: {
    ru: `Автокорреляция не обнаружена: обычная регрессия здесь тоже подходит.`,
    en: `No autocorrelation was detected: ordinary regression is suitable here as well.`,
    pt: `Não foi detetada autocorrelação: a regressão habitual também serve aqui.`,
  },
  serial_left: {
    ru: `После учёта ρ остатки всё ещё связаны (Льюнг–Бокс, P = {p}). Возможны сезонность или изгиб тренда: посмотрите на график автокорреляции.`,
    en: `After accounting for ρ the residuals are still correlated (Ljung–Box, P = {p}). There may be seasonality or a bend in the trend: look at the autocorrelation plot.`,
    pt: `Depois de considerar ρ, os resíduos continuam correlacionados (Ljung–Box, P = {p}). Pode haver sazonalidade ou uma curva na tendência: veja o gráfico de autocorrelação.`,
  },
  kappa_one_level: {
    ru: `Все оценки в одной категории: случайное согласие тоже 100%, и каппа не определена.`,
    en: `All ratings are in one category: chance agreement is also 100% and kappa is undefined.`,
    pt: `Todas as classificações estão numa categoria: a concordância por acaso também é 100% e o kappa não está definido.`,
  },
  kappa_many_levels: {
    ru: `Категорий {k}, больше {max}: это похоже на измерения, а не на категории. Для чисел смотрят разности двух измерений, а не совпадения.`,
    en: `{k} categories, more than {max}: these look like measurements, not categories. For numbers, look at the differences between the two measurements, not at matches.`,
    pt: `{k} categorias, mais de {max}: parecem medições e não categorias. Para números veem-se as diferenças entre as duas medições, não as coincidências.`,
  },
  kappa_order: {
    ru: `Порядок категорий не задан, взят такой: {levels}. Веса считают шаги по нему: проверьте и при необходимости впишите свой.`,
    en: `The order of the categories is not set, this one is used: {levels}. The weights count steps along it: check it and enter your own if needed.`,
    pt: `A ordem das categorias não foi indicada, usa-se esta: {levels}. Os pesos contam passos nessa ordem: verifique-a e indique a sua se for preciso.`,
  },
  kappa_use_weights: {
    ru: `Категории упорядочены, а промах на одну здесь считается полным несогласием. Чтобы засчитать близкие оценки, выберите веса.`,
    en: `The categories are ordered, yet a miss by one counts here as full disagreement. To give credit for close ratings, choose weights.`,
    pt: `As categorias são ordenadas, mas falhar por uma conta aqui como desacordo total. Para contar classificações próximas, escolha pesos.`,
  },
  kappa_perfect: {
    ru: `Все оценки совпали. ДИ каппы по этой формуле не построить: смотрите ДИ доли совпадений.`,
    en: `All ratings match. This formula gives no CI for kappa: look at the CI of the share of matches.`,
    pt: `Todas as classificações coincidem. Esta fórmula não dá IC para o kappa: veja o IC da proporção de coincidências.`,
  },
  kappa_small: {
    ru: `Объектов {n}, из них вне самой частой категории около {rest}. Этого мало: настоящий ДИ каппы шире показанного.`,
    en: `{n} units, about {rest} of them outside the most frequent category. This is few: the true CI of kappa is wider than shown.`,
    pt: `{n} unidades, cerca de {rest} fora da categoria mais frequente. É pouco: o verdadeiro IC do kappa é mais largo do que o mostrado.`,
  },
  kappa_paradox: {
    ru: `Совпадений {p}%, а каппа невелика: «{level}» занимает {share}% оценок, и почти столько же совпадений дал бы случай. Приведите в отчёте и каппу, и согласие по категориям.`,
    en: `{p}% of the ratings match, yet kappa is modest: “{level}” takes {share}% of the ratings, and chance alone would give almost as many matches. Report both kappa and the agreement by category.`,
    pt: `{p}% das classificações coincidem, mas o kappa é modesto: «{level}» ocupa {share}% das classificações e o acaso daria quase tantas coincidências. Indique no relatório o kappa e a concordância por categoria.`,
  },
  kappa_bias: {
    ru: `Наблюдатели пользуются категориями с разной частотой (тест Стюарта–Максвелла, P = {p}): один из них строже. Договоритесь об определениях категорий.`,
    en: `The raters use the categories with different frequency (Stuart–Maxwell test, P = {p}): one of them is stricter. Agree on the definitions of the categories.`,
    pt: `Os avaliadores usam as categorias com frequência diferente (teste de Stuart–Maxwell, P = {p}): um deles é mais severo. Combinem as definições das categorias.`,
  },
  icc_choose: {
    ru: `Выберите хотя бы две колонки измерений: по одной на прибор или наблюдателя. Если таблица длинная, назначьте колонки измерений, объекта и наблюдателя.`,
    en: `Choose at least two columns of measurements, one per instrument or rater. If the table is long, assign the columns of measurements, units and raters.`,
    pt: `Escolha pelo menos duas colunas de medições, uma por aparelho ou avaliador. Se a tabela for longa, atribua as colunas das medições, das unidades e dos avaliadores.`,
  },
  icc_need_subject: {
    ru: `Назначьте колонку объекта: по ней видно, какие измерения относятся к одному растению или пробе.`,
    en: `Assign the column of units: it shows which measurements belong to one plant or sample.`,
    pt: `Atribua a coluna das unidades: mostra que medições pertencem à mesma planta ou amostra.`,
  },
  icc_need_rater: {
    ru: `Назначьте колонку наблюдателя или прибора. Если неизвестно, кто измерял, выберите это в поле «Что считать согласием».`,
    en: `Assign the column of raters or instruments. If it is unknown who measured, choose that in the field “What counts as agreement”.`,
    pt: `Atribua a coluna dos avaliadores ou aparelhos. Se não se souber quem mediu, escolha isso no campo «O que conta como concordância».`,
  },
  icc_replicates: {
    ru: `Объект «{s}» измерен наблюдателем «{r}» несколько раз. Усредните повторы. Или, чтобы оценить сами повторы, уберите колонку наблюдателя и выберите «кто измерял, неизвестно».`,
    en: `Unit “{s}” was measured by rater “{r}” several times. Average the replicates. Or, to assess the replicates themselves, remove the column of raters and choose “who measured is unknown”.`,
    pt: `A unidade «{s}» foi medida pelo avaliador «{r}» várias vezes. Calcule a média das repetições. Ou, para avaliar as próprias repetições, retire a coluna dos avaliadores e escolha «não se sabe quem mediu».`,
  },
  icc_one_rater: {
    ru: `На каждый объект приходится одно измерение: согласие не с чем сравнить.`,
    en: `There is one measurement per unit: there is nothing to compare for agreement.`,
    pt: `Há uma só medição por unidade: não há com que comparar a concordância.`,
  },
  icc_incomplete: {
    ru: `Объектов с неполным набором измерений: {n}. Они исключены: для ICC каждый объект должен быть измерен всеми.`,
    en: `Units with an incomplete set of measurements: {n}. They are excluded: for ICC every unit must be measured by all.`,
    pt: `Unidades com um conjunto incompleto de medições: {n}. Foram excluídas: para o ICC cada unidade tem de ser medida por todos.`,
  },
  icc_few_objects: {
    ru: `Объектов с полным набором измерений {n}. Нужно хотя бы 3, а лучше 30.`,
    en: `Units with a complete set of measurements: {n}. At least 3 are needed, preferably 30.`,
    pt: `Unidades com um conjunto completo de medições: {n}. São precisas pelo menos 3, de preferência 30.`,
  },
  icc_no_spread: {
    ru: `Средние всех объектов одинаковы: ICC нечего делить.`,
    en: `The means of all units are the same: there is nothing for ICC to divide.`,
    pt: `As médias de todas as unidades são iguais: o ICC não tem o que dividir.`,
  },
  icc_no_error: {
    ru: `Измерения различаются разве что постоянным сдвигом: ошибки нет, ДИ не построить. Проверьте, не скопирована ли колонка.`,
    en: `The measurements differ by a constant shift at most: there is no error and no CI can be built. Check whether a column was copied.`,
    pt: `As medições diferem quando muito por um desvio constante: não há erro e não se pode construir o IC. Verifique se uma coluna foi copiada.`,
  },
  icc_negative: {
    ru: `ICC не больше нуля: объекты различаются не сильнее, чем повторные измерения одного объекта. Либо объекты слишком похожи, либо измерение слишком грубое.`,
    en: `ICC is not above zero: the units differ no more than repeated measurements of one unit. Either the units are too similar or the measurement is too rough.`,
    pt: `O ICC não passa de zero: as unidades não diferem mais do que medições repetidas da mesma unidade. Ou as unidades são demasiado parecidas, ou a medição é demasiado grosseira.`,
  },
  icc_shift: {
    ru: `Есть систематический сдвиг: «{high}» в среднем даёт на {d} больше, чем «{low}». Его можно убрать калибровкой, а случайную ошибку нельзя.`,
    en: `There is a systematic shift: “{high}” reads {d} higher on average than “{low}”. Calibration can remove it; it cannot remove random error.`,
    pt: `Há um desvio sistemático: «{high}» dá em média mais {d} do que «{low}». Uma calibração pode retirá-lo; o erro aleatório não.`,
  },
  icc_few_raters: {
    ru: `Наблюдателей {k}: по ним трудно судить, насколько вообще различаются наблюдатели или приборы. Настоящий ДИ для ICC(A) шире показанного.`,
    en: `{k} raters: it is hard to judge from them how much raters or instruments differ in general. The true CI for ICC(A) is wider than shown.`,
    pt: `{k} avaliadores: é difícil julgar por eles quanto diferem em geral os avaliadores ou aparelhos. O verdadeiro IC do ICC(A) é mais largo do que o mostrado.`,
  },
  ba_few: {
    ru: `Объектов с двумя измерениями {n}, нужно хотя бы {min}. Для узких пределов согласия берут около 100.`,
    en: `Units with two measurements: {n}, at least {min} are needed. For narrow limits of agreement about 100 are used.`,
    pt: `Unidades com duas medições: {n}, são precisas pelo menos {min}. Para limites de concordância estreitos usam-se cerca de 100.`,
  },
  ba_not_positive: {
    ru: `Измерений, равных нулю или меньше: {n}. Отношение для них не посчитать: выберите разность.`,
    en: `Measurements equal to zero or below: {n}. A ratio cannot be computed for them: choose the difference.`,
    pt: `Medições iguais a zero ou inferiores: {n}. Para elas não se pode calcular a razão: escolha a diferença.`,
  },
  ba_no_spread: {
    ru: `Разность у всех объектов одна и та же: проверьте, не получена ли одна колонка из другой.`,
    en: `The difference is the same for all units: check whether one column was made from the other.`,
    pt: `A diferença é a mesma em todas as unidades: verifique se uma coluna foi obtida da outra.`,
  },
  ba_spread_ratio: {
    ru: `Разброс разностей растёт с величиной (P = {p}): на малых объектах пределы слишком широкие, на больших слишком узкие. Выберите «отношение».`,
    en: `The spread of the differences grows with size (P = {p}): the limits are too wide on small units and too narrow on large ones. Choose “ratio”.`,
    pt: `A dispersão das diferenças cresce com a grandeza (P = {p}): os limites são largos demais nas unidades pequenas e estreitos demais nas grandes. Escolha «razão».`,
  },
  ba_spread: {
    ru: `Разброс меняется с величиной (P = {p}): одни пределы на весь диапазон неточны. Сравните приборы отдельно на малых и больших объектах.`,
    en: `The spread changes with size (P = {p}): one pair of limits for the whole range is inaccurate. Compare the instruments separately on small and large units.`,
    pt: `A dispersão muda com a grandeza (P = {p}): um só par de limites para toda a gama é impreciso. Compare os aparelhos separadamente nas unidades pequenas e grandes.`,
  },
  ba_trend: {
    ru: `Сдвиг меняется с величиной (P = {p}): среднее по всем объектам описывает его плохо. Смотрите наклон на графике.`,
    en: `The bias changes with size (P = {p}): the mean over all units describes it poorly. Look at the slope on the plot.`,
    pt: `O desvio muda com a grandeza (P = {p}): a média de todas as unidades descreve-o mal. Veja o declive no gráfico.`,
  },
  ba_not_normal: {
    ru: `Разности не похожи на нормальные (Шапиро–Уилк, P = {p}). Внутри пределов {k} из {n}: сравните с ожидаемыми 95% и поищите выбросы.`,
    en: `The differences do not look normal (Shapiro–Wilk, P = {p}). {k} of {n} are inside the limits: compare with the expected 95% and look for outliers.`,
    pt: `As diferenças não parecem normais (Shapiro–Wilk, P = {p}). Dentro dos limites estão {k} de {n}: compare com os 95% esperados e procure valores atípicos.`,
  },
  ba_no_limit: {
    ru: `Впишите допустимую разницу, и BioStat скажет, можно ли заменить один прибор другим. Её задаёт ваша задача, а не статистика.`,
    en: `Enter the allowed difference and BioStat will say whether one instrument can replace the other. It is set by your task, not by statistics.`,
    pt: `Indique a diferença admissível e o BioStat dirá se um aparelho pode substituir o outro. É a sua tarefa que a define, não a estatística.`,
  },
  cochran_levels: {
    ru: `Нужен исход с двумя уровнями, например «да» и «нет», а уровней {k}. Для баллов есть тест Фридмана.`,
    en: `An outcome with two levels is needed, such as “yes” and “no”, but there are {k}. For scores there is the Friedman test.`,
    pt: `É preciso um resultado com dois níveis, por exemplo «sim» e «não», mas há {k}. Para pontuações existe o teste de Friedman.`,
  },
  cochran_duplicates: {
    ru: `Объект «{s}» встречается в условии «{c}» несколько раз. Нужна одна строка на объект в каждом условии: проверьте колонку объекта или сведите повторы к одному ответу.`,
    en: `Unit “{s}” appears under condition “{c}” several times. One row per unit in each condition is needed: check the column of units or reduce the replicates to one answer.`,
    pt: `A unidade «{s}» aparece várias vezes na condição «{c}». É precisa uma linha por unidade em cada condição: verifique a coluna das unidades ou reduza as repetições a uma resposta.`,
  },
  cochran_incomplete: {
    ru: `Объектов без ответа хотя бы в одном условии: {n}. Они исключены: Q сравнивает ответы одного объекта во всех условиях. Если таких много, возьмите GLMM.`,
    en: `Units without an answer in at least one condition: {n}. They are excluded: Q compares the answers of one unit in all conditions. If there are many, use a GLMM.`,
    pt: `Unidades sem resposta em pelo menos uma condição: {n}. Foram excluídas: Q compara as respostas de uma unidade em todas as condições. Se forem muitas, use um GLMM.`,
  },
  cochran_few: {
    ru: `Полных объектов {n}, условий {k}. Нужно хотя бы 2 объекта и 2 условия.`,
    en: `Complete units: {n}, conditions: {k}. At least 2 units and 2 conditions are needed.`,
    pt: `Unidades completas: {n}, condições: {k}. São precisas pelo menos 2 unidades e 2 condições.`,
  },
  cochran_no_change: {
    ru: `У каждого объекта ответ во всех условиях один и тот же: различий нет, P = 1.`,
    en: `Each unit gives the same answer in all conditions: there are no differences, P = 1.`,
    pt: `Cada unidade dá a mesma resposta em todas as condições: não há diferenças, P = 1.`,
  },
  cochran_few_changes: {
    ru: `Ответ меняется только у {k} объектов из {n}. Остальные о различии условий ничего не говорят, поэтому мощность меньше, чем кажется по числу объектов.`,
    en: `The answer changes in only {k} units of {n}. The rest say nothing about the difference between conditions, so the power is lower than the number of units suggests.`,
    pt: `A resposta muda só em {k} unidades de {n}. As restantes nada dizem sobre a diferença entre condições, por isso a potência é menor do que o número de unidades sugere.`,
  },
  cochran_two: {
    ru: `Условий всего два: это тот же тест Мак-Немара.`,
    en: `There are only two conditions: this is the same as the McNemar test.`,
    pt: `Há só duas condições: é o mesmo que o teste de McNemar.`,
  },
  partial_no_controls: {
    ru: `Не выбрано, что учесть. Назначьте числовые переменные, колонку групп или и то и другое; без них это обычная корреляция.`,
    en: `Nothing to account for is chosen. Assign numeric variables, a group column or both; without them this is an ordinary correlation.`,
    pt: `Não foi escolhido o que ter em conta. Atribua variáveis numéricas, uma coluna de grupos ou ambas; sem elas é uma correlação comum.`,
  },
  partial_same: {
    ru: `X и Y — одна и та же колонка. Выберите две разные.`,
    en: `X and Y are the same column. Choose two different ones.`,
    pt: `X e Y são a mesma coluna. Escolha duas diferentes.`,
  },
  partial_constant: {
    ru: `Колонка «{c}» не варьирует: корреляция не определена.`,
    en: `Column “{c}” does not vary: the correlation is undefined.`,
    pt: `A coluna «{c}» não varia: a correlação é indefinida.`,
  },
  partial_flat_controls: {
    ru: `То, что выбрано учесть, во всех строках одинаково: учитывать нечего.`,
    en: `What was chosen to account for is the same in all rows: there is nothing to account for.`,
    pt: `O que foi escolhido para ter em conta é igual em todas as linhas: não há nada a ter em conta.`,
  },
  partial_few: {
    ru: `Полных строк {n}, а на учитываемые переменные уходит степеней свободы: {q}. Для проверки связи их не остаётся: учитывайте меньше или соберите больше данных.`,
    en: `Complete rows: {n}, and what is accounted for takes {q} degrees of freedom. None are left to test the association: account for less or collect more data.`,
    pt: `Linhas completas: {n}, e o que se tem em conta gasta {q} graus de liberdade. Não resta nenhum para testar a associação: tenha menos em conta ou recolha mais dados.`,
  },
  partial_determined: {
    ru: `Учитываемые переменные полностью предсказывают X или Y: после учёта ничего не остаётся. Проверьте, нет ли среди них пересчёта той же величины или колонки с меткой каждой строки.`,
    en: `What is accounted for predicts X or Y completely: nothing remains afterwards. Check whether it includes the same quantity recalculated or a column that labels every row.`,
    pt: `O que se tem em conta prevê X ou Y por completo: depois não resta nada. Verifique se inclui a mesma grandeza recalculada ou uma coluna que identifica cada linha.`,
  },
  partial_vanishes: {
    ru: `Без учёта r = {r}, с учётом — {p}, и связь уже не обнаруживается. Похоже, она держалась на том, что учтено.`,
    en: `Not accounting for anything r = {r}, after accounting {p}, and the association is no longer detected. It seems to have rested on what is accounted for.`,
    pt: `Sem ter nada em conta r = {r}, depois {p}, e a associação já não é detetada. Parece que assentava no que se teve em conta.`,
  },
  partial_sign: {
    ru: `Знак связи изменился: было {r}, стало {p}. Это парадокс Симпсона: общая картина и картина при равных условиях противоположны. Сообщайте обе.`,
    en: `The sign of the association changed: it was {r}, it became {p}. This is Simpson’s paradox: the overall picture and the picture under equal conditions are opposite. Report both.`,
    pt: `O sinal da associação mudou: era {r}, passou a {p}. É o paradoxo de Simpson: o quadro geral e o quadro em condições iguais são opostos. Comunique ambos.`,
  },
  partial_revealed: {
    ru: `Связь проявилась только после учёта: было r = {r}, стало {p}. Раньше её скрывал разброс, который создавали учтённые переменные.`,
    en: `The association showed only after accounting: it was r = {r}, it became {p}. It had been hidden by the variation that the accounted variables created.`,
    pt: `A associação só se revelou depois: era r = {r}, passou a {p}. Estava escondida pela variação criada pelas variáveis tidas em conta.`,
  },
  partial_causes: {
    ru: `Учитывайте то, что влияет и на X, и на Y. Следствие X или Y учитывать нельзя: оно само создаёт или прячет связь. Причинности частная корреляция не доказывает.`,
    en: `Account for what affects both X and Y. A consequence of X or Y must not be accounted for: it creates or hides an association by itself. A partial correlation does not prove causation.`,
    pt: `Tenha em conta o que influencia tanto X como Y. Uma consequência de X ou Y não deve entrar: ela própria cria ou esconde uma associação. A correlação parcial não prova causalidade.`,
  },
  kendall_monotonic: {
    ru: `τ измеряет монотонную связь: чаще ли больший X встречается с большим Y. Причинности он не доказывает. Если X — время, соседние значения должны быть независимы: при автокорреляции P занижен.`,
    en: `τ measures a monotonic association: whether a larger X more often goes with a larger Y. It does not prove causation. If X is time, neighboring values must be independent: with autocorrelation P is too small.`,
    pt: `τ mede uma associação monótona: se um X maior aparece mais vezes com um Y maior. Não prova causalidade. Se X é tempo, os valores vizinhos têm de ser independentes: com autocorrelação o P sai demasiado pequeno.`,
  },
  kendall_ci_differs: {
    ru: `P и ДИ для τ у самой границы расходятся. Это не ошибка: P считается в предположении, что связи нет, а ДИ — по разбросу согласия самих точек. О наличии связи судите по P, о её силе — по ДИ.`,
    en: `P and the CI for τ disagree right at the border. This is not an error: P is computed assuming no association, the CI from how unevenly the points themselves agree. Judge whether there is an association by P and how strong it is by the CI.`,
    pt: `O P e o IC de τ divergem mesmo na fronteira. Não é um erro: o P calcula-se supondo que não há associação e o IC a partir de quão desigual é a concordância dos próprios pontos. Avalie se há associação pelo P e quão forte é pelo IC.`,
  },
  kendall_many: {
    ru: `Точек {n}, больше {limit}: наклонов всех пар слишком много, прямая Тейла–Сена не построена. τ и P посчитаны по всем точкам.`,
    en: `There are {n} points, more than {limit}: there are too many slopes of all pairs, so the Theil–Sen line is not drawn. τ and P use all the points.`,
    pt: `Há {n} pontos, mais de {limit}: os declives de todos os pares são demasiados, por isso a reta de Theil–Sen não foi traçada. τ e P usam todos os pontos.`,
  },
  alpha_too_small: {
    ru: `Нужно не меньше трёх вариантов и двух блоков.`,
    en: `At least three treatments and two blocks are needed.`,
    pt: `São precisos pelo menos três tratamentos e dois blocos.`,
  },
  alpha_repeat_in_block: {
    ru: `Вариант повторяется внутри блока: это не неполные блоки (или метки блоков повторяются в разных повторностях — укажите колонку повторностей).`,
    en: `A treatment repeats within a block: these are not incomplete blocks (or block labels repeat across replicates — select the replicate column).`,
    pt: `Um tratamento repete-se dentro de um bloco: não são blocos incompletos (ou os rótulos dos blocos repetem-se entre repetições — indique a coluna das repetições).`,
  },
  alpha_complete_blocks: {
    ru: `Блоки полные (в блоке все варианты) — это RCBD.`,
    en: `The blocks are complete (every treatment in each block) — this is an RCBD.`,
    pt: `Os blocos são completos (todos os tratamentos em cada bloco) — é um RCBD.`,
  },
  alpha_not_resolvable: {
    ru: `В повторности не все варианты по одному разу: план не разрешимый — анализ верен, эффективность против RCBD не считается.`,
    en: `Not every treatment appears once per replicate: the design is not resolvable — the analysis is valid, but efficiency relative to RCBD is not computed.`,
    pt: `Nem todos os tratamentos aparecem uma vez por repetição: o plano não é resolúvel — a análise é válida, mas a eficiência face ao RCBD não é calculada.`,
  },
  alpha_unequal_blocks: {
    ru: `Блоки разного размера — анализ верен, средние скорректированы.`,
    en: `Blocks differ in size — the analysis is valid and the means are adjusted.`,
    pt: `Os blocos têm tamanhos diferentes — a análise é válida e as médias são ajustadas.`,
  },
  alpha_no_block_variance: {
    ru: `Дисперсия блоков не больше нуля: неполные блоки не уменьшили ошибку, REML совпадает с анализом без блоков.`,
    en: `The block variance is not above zero: the incomplete blocks did not reduce the error, and REML matches the analysis without blocks.`,
    pt: `A variância dos blocos não é maior do que zero: os blocos incompletos não reduziram o erro e o REML coincide com a análise sem blocos.`,
  },
  h2_no_genetic_variance: {
    ru: `Оценка σ²g не больше нуля: генотипической изменчивости по этим данным не видно, H² не определена.`,
    en: `The σ²g estimate is not above zero: these data show no genotypic variation, and H² is undefined.`,
    pt: `A estimativa de σ²g não é maior do que zero: estes dados não mostram variação genotípica e H² fica indefinida.`,
  },
  h2_few_genotypes: {
    ru: `Нужно не меньше трёх сортов.`,
    en: `At least three genotypes are needed.`,
    pt: `São precisos pelo menos três genótipos.`,
  },
  h2_no_reps: {
    ru: `Нужны повторности: у каждого сорта одно наблюдение — σ²g и σ²e не разделить.`,
    en: `Replicates are needed: each genotype has one observation, so σ²g and σ²e cannot be separated.`,
    pt: `São precisas repetições: cada genótipo tem uma observação, por isso σ²g e σ²e não se separam.`,
  },
  h2_unbalanced: {
    ru: `План несбалансирован: в H²станд e = {e} и r = {r} — гармонические средние, оценка приближённая; точнее H² по Каллису.`,
    en: `The design is unbalanced: in standard H² e = {e} and r = {r} are harmonic means, so the estimate is approximate; Cullis H² is more accurate.`,
    pt: `O plano é desequilibrado: na H² padrão e = {e} e r = {r} são médias harmónicas, a estimativa é aproximada; a H² de Cullis é mais exata.`,
  },
  stab_no_reps: {
    ru: `Повторностей нет: bᵢ и отклонения от линии считаются, а F для S²d не строится — нужна ошибка повторностей.`,
    en: `There are no replicates: bᵢ and deviations from the line are computed, but no F test for S²d — it needs the replicate error.`,
    pt: `Não há repetições: bᵢ e os desvios da reta são calculados, mas não há teste F para S²d — é preciso o erro das repetições.`,
  },
  stab_unequal_reps: {
    ru: `Число повторностей в ячейках разное: анализ по средним ячеек, F для S²d не строится.`,
    en: `The number of replicates differs between cells: the analysis uses cell means and no F test for S²d is made.`,
    pt: `O número de repetições difere entre células: a análise usa as médias das células e não há teste F para S²d.`,
  },
  stab_no_index: {
    ru: `Среды не различаются по среднему — индекса среды нет, наклоны не определены.`,
    en: `The environments do not differ in mean — there is no environmental index and the slopes are undefined.`,
    pt: `Os ambientes não diferem na média — não há índice ambiental e os declives ficam indefinidos.`,
  },
  strip_plot_blocks: {
    ru: `Для полос нужно хотя бы два блока: ошибки полос — это взаимодействия блоков с A и с B.`,
    en: `A strip-plot needs at least two blocks: the strip errors are the interactions of blocks with A and with B.`,
    pt: `As faixas precisam de pelo menos dois blocos: os erros das faixas são as interações dos blocos com A e com B.`,
  },
  strip_plot_invalid: {
    ru: `Не полный план полос: в каждом блоке каждое сочетание A × B должно встречаться ровно один раз.`,
    en: `Not a complete strip-plot: every A × B combination must occur exactly once in each block.`,
    pt: `Não é um plano de faixas completo: cada combinação A × B deve ocorrer exatamente uma vez em cada bloco.`,
  },
  bibd_invalid: {
    ru: `Не BIBD: вариант не должен повторяться в блоке, блоки одного размера, повторность равная и каждая пара вариантов встречается в блоках одинаковое число раз (λ). Для других неполных блоков нужен общий анализ (гл. 11, 16).`,
    en: `Not a BIBD: no treatment may repeat within a block, blocks must be the same size, replication equal and every pair of treatments must share blocks equally often (λ). Other incomplete-block designs need a general analysis (ch. 11, 16).`,
    pt: `Não é um BIBD: nenhum tratamento pode repetir-se num bloco, os blocos devem ter o mesmo tamanho, a repetição deve ser igual e cada par de tratamentos deve partilhar blocos o mesmo número de vezes (λ). Outros delineamentos em blocos incompletos requerem uma análise geral (cap. 11, 16).`,
  },
  bibd_complete_blocks: {
    ru: `Блоки содержат все варианты — это RCBD: используйте блочный ANOVA.`,
    en: `Blocks contain all treatments: this is an RCBD, use the randomized block ANOVA.`,
    pt: `Os blocos contêm todos os tratamentos: é um RCBD, use a ANOVA em blocos.`,
  },
  bibd_no_block_residual: {
    ru: `Число блоков равно числу вариантов: в страте блоков нет остаточных df, межблочный F не строится. Объединение внутри- и межблочной информации — смешанная модель (гл. 16).`,
    en: `The number of blocks equals the number of treatments: the block stratum has no residual df, so no between-block F. Combining intra- and inter-block information needs a mixed model (ch. 16).`,
    pt: `O número de blocos é igual ao de tratamentos: o estrato de blocos não tem df residuais, pelo que não há F entre blocos. Combinar a informação intra e interblocos requer um modelo misto (cap. 16).`,
  },
  power_invalid: {
    ru: `Задайте разность δ > 0, которую опыт должен обнаружить, и целевую мощность между 0 и 1.`,
    en: `Set a difference δ > 0 that the experiment should detect and a target power between 0 and 1.`,
    pt: `Defina uma diferença δ > 0 que a experiência deve detetar e uma potência pretendida entre 0 e 1.`,
  },
  power_not_reached: {
    ru: `Целевая мощность не достигнута до {n_max} повторностей: уменьшите число вариантов, снизьте фоновую вариацию или повторите опыт.`,
    en: `The target power is not reached within {n_max} replicates: reduce the number of treatments, lower the background variation or repeat the experiment.`,
    pt: `A potência pretendida não é atingida até {n_max} repetições: reduza o número de tratamentos, diminua a variação de fundo ou repita a experiência.`,
  },
  few_residual_df: {
    ru: `При n = {n} остаточных df {df} < 10: фоновая вариация в опыте будет оценена ненадёжно; правило — 10–20 df (Welham, стр. 245, 521).`,
    en: `With n = {n} there are {df} < 10 residual df: the background variation of the experiment will be poorly estimated; the rule is 10–20 df (Welham, pp. 245, 521).`,
    pt: `Com n = {n} há {df} < 10 df residuais: a variação de fundo da experiência será mal estimada; a regra é 10–20 df (Welham, pp. 245, 521).`,
  },
  pilot_few_df: {
    ru: `s² пилота оценена по {df} остаточным df — неточно. При верхней 80 % границе s² = {s2_upper} нужно n = {n}.`,
    en: `The pilot s² is based on {df} residual df — an imprecise estimate. At its upper 80% bound, s² = {s2_upper}, n = {n} is needed.`,
    pt: `O s² do piloto baseia-se em {df} gl residuais — uma estimativa imprecisa. No seu limite superior de 80 %, s² = {s2_upper}, são necessárias n = {n} repetições.`,
  },
  pilot_few_df_unreached: {
    ru: `s² пилота оценена по {df} остаточным df — неточно. При верхней 80 % границе s² = {s2_upper} цель не достигается до n = {n_max}.`,
    en: `The pilot s² is based on {df} residual df — an imprecise estimate. At its upper 80% bound, s² = {s2_upper}, the target is not reached within n = {n_max}.`,
    pt: `O s² do piloto baseia-se em {df} gl residuais — uma estimativa imprecisa. No seu limite superior de 80 %, s² = {s2_upper}, o objetivo não é atingido até n = {n_max}.`,
  },
  equivalence_invalid: {
    ru: `Укажите стандарт (уровень или комбинацию уровней, как в данных) и границу эквивалентности c > 0.`,
    en: `Specify the standard (a level or combination of levels as in the data) and an equivalence margin c > 0.`,
    pt: `Indique o padrão (um nível ou combinação de níveis como nos dados) e uma margem de equivalência c > 0.`,
  },
  equivalence_inconclusive: {
    ru: `Ни эквивалентность, ни неэквивалентность не доказаны: опыту не хватает точности для выбранной границы c.`,
    en: `Neither equivalence nor inequivalence is shown: the experiment is not precise enough for the chosen margin c.`,
    pt: `Não se demonstra equivalência nem não equivalência: a experiência não é suficientemente precisa para a margem c escolhida.`,
  },
  curve_lack_of_fit: {
    ru: `Отклонения средних по уровням x от кривой значимы: модель не описывает зависимость (гл. 12.8).`,
    en: `Deviations of the means at each x from the fitted curve are significant: the model does not describe the relationship (Section 12.8).`,
    pt: `Os desvios das médias em cada x em relação à curva são significativos: o modelo não descreve a relação (Secção 12.8).`,
  },
  x_transform_domain: {
    ru: `Значения x + c вне области преобразования (log и 1/x — только положительные, √ — неотрицательные). Задайте сдвиг c для x.`,
    en: `Values of x + c are outside the transformation's domain (log and 1/x need positive values, √ non-negative ones). Set an offset c for x.`,
    pt: `Valores de x + c fora do domínio da transformação (log e 1/x exigem valores positivos, √ não negativos). Defina um desvio c para x.`,
  },
  curve_extrapolation: {
    ru: `Предсказание вне диапазона x [{low}; {high}]: {points}. Форма кривой за пределами данных ничем не ограничена — не экстраполируй.`,
    en: `Prediction outside the x range [{low}; {high}]: {points}. Nothing constrains the curve beyond the data — do not extrapolate.`,
    pt: `Previsão fora do intervalo de x [{low}; {high}]: {points}. Nada restringe a curva fora dos dados — não extrapole.`,
  },
  poly_degree_too_high: {
    ru: `Порядок {degree} требует не меньше {degree}+1 различных значений x (есть {distinct}).`,
    en: `Order {degree} needs at least {degree}+1 distinct x values (there are {distinct}).`,
    pt: `A ordem {degree} exige pelo menos {degree}+1 valores distintos de x (existem {distinct}).`,
  },
  poly_interpolates: {
    ru: `Полином порядка k − 1 проходит через средние при каждом x: это переподгонка, интерполяция между точками ненадёжна.`,
    en: `A polynomial of order k − 1 passes through the mean at every x: this is over-fitting and interpolation between points is unreliable.`,
    pt: `Um polinómio de ordem k − 1 passa pela média em cada x: é sobreajustamento e a interpolação entre pontos não é fiável.`,
  },
  poly_top_not_significant: {
    ru: `Старший член {term} незначим (P = {p}): достаточно полинома на порядок ниже (младшие члены сохраняются).`,
    en: `The highest term {term} is not significant (P = {p}): a polynomial one order lower suffices (lower-order terms are kept).`,
    pt: `O termo de maior ordem {term} não é significativo (P = {p}): basta um polinómio de ordem inferior (os termos de ordem inferior mantêm-se).`,
  },
  poly_collinearity: {
    ru: `VIF > 10: {variables}. Простые степени коллинеарны — центрируйте x или используйте ортогональные полиномы.`,
    en: `VIF > 10: {variables}. Simple powers are collinear — center x or use orthogonal polynomials.`,
    pt: `VIF > 10: {variables}. As potências simples são colineares — centre x ou use polinómios ortogonais.`,
  },
  trig_rank: {
    ru: `sin и cos линейно зависимы на этих временах: слишком мало различных фаз для заданного числа гармоник.`,
    en: `The sine and cosine terms are linearly dependent at these times: too few distinct phases for the requested number of harmonics.`,
    pt: `Os termos seno e cosseno são linearmente dependentes nestes tempos: poucas fases distintas para o número de harmónicos pedido.`,
  },
  nonlinear_far_origin: {
    ru: `x лежит далеко от нуля ({low}–{high}), а β этой кривой относится к x = 0: оценка выходит огромной, а подгонка может не сойтись. Отсчитывайте x от начала опыта — например, вместо x возьмите x − {low}.`,
    en: `x lies far from zero ({low}–{high}), while β of this curve refers to x = 0: the estimate becomes huge and the fit may fail. Count x from the start of the experiment, for example use x − {low}.`,
    pt: `x está longe de zero ({low}–{high}), mas o β desta curva refere-se a x = 0: a estimativa fica enorme e o ajuste pode falhar. Conte x desde o início do ensaio, por exemplo use x − {low}.`,
  },
  nonlinear_not_converged: {
    ru: `Итерации нелинейной регрессии не сошлись: задайте начальные значения параметров или выберите другую кривую.`,
    en: `The nonlinear regression iterations did not converge: give starting values for the parameters or choose another curve.`,
    pt: `As iterações da regressão não linear não convergiram: indique valores iniciais dos parâmetros ou escolha outra curva.`,
  },
  nonlinear_undetermined: {
    ru: `По этим данным параметр не определяется: {terms}. Его SE в тысячи раз больше оценки, поэтому SE, ДИ и P не показаны. Обычно это значит, что изгиба этой формы в данных нет: возьмите кривую проще.`,
    en: `These data do not determine the parameter: {terms}. Its SE is thousands of times larger than the estimate, so SE, CI and P are not shown. Usually this means the data have no bend of this shape: take a simpler curve.`,
    pt: `Estes dados não determinam o parâmetro: {terms}. O seu SE é milhares de vezes maior do que a estimativa, por isso SE, IC e P não são mostrados. Em geral significa que os dados não têm uma curvatura desta forma: escolha uma curva mais simples.`,
  },
  nonlinear_approximate: {
    ru: `SE, t и F нелинейной модели приближённые (линеаризация); разные программы могут давать немного разные значения. Проверьте кривую на графике.`,
    en: `SEs, t and F for a nonlinear model are approximate (linearization); different software may give slightly different values. Check the curve on the plot.`,
    pt: `Os erros padrão, t e F de um modelo não linear são aproximados (linearização); programas diferentes podem dar valores ligeiramente diferentes. Verifique a curva no gráfico.`,
  },
  nonlinear_degenerate: {
    ru: `Точка перегиба δ = {delta} вне диапазона x: в данных нет обеих частей S-кривой, асимптоты не оцениваются. Выберите кривую с одной асимптотой.`,
    en: `The inflexion point δ = {delta} lies outside the x range: the data do not cover both parts of the S-curve, so the asymptotes are not estimable. Choose a curve with a single asymptote.`,
    pt: `O ponto de inflexão δ = {delta} está fora do intervalo de x: os dados não cobrem as duas partes da curva em S e as assíntotas não são estimáveis. Escolha uma curva com uma só assíntota.`,
  },
  curve_models_failed: {
    ru: `Не удалось подогнать: {models} (недопустимое преобразование, слишком высокий порядок или нет сходимости).`,
    en: `Could not fit: {models} (inadmissible transformation, order too high or no convergence).`,
    pt: `Não foi possível ajustar: {models} (transformação inadmissível, ordem demasiado alta ou sem convergência).`,
  },
  surface_no_pure_error: {
    ru: `Нет повторов комбинаций переменных: задайте ResMS и df чистой ошибки из анализа исходных данных.`,
    en: `There are no replicated combinations of the variates: give the pure-error ResMS and df from the analysis of the raw data.`,
    pt: `Não há combinações repetidas das variáveis: indique o ResMS e os gl do erro puro da análise dos dados originais.`,
  },
  surface_too_few_cells: {
    ru: `Различных комбинаций переменных должно быть больше числа членов поверхности.`,
    en: `There must be more distinct (x1, x2) combinations than surface terms.`,
    pt: `Tem de haver mais combinações (x1, x2) distintas do que termos da superfície.`,
  },
  surface_lack_of_fit: {
    ru: `Средние вариантов значимо отклоняются от поверхности: добавьте члены более высокого порядка.`,
    en: `The treatment means deviate significantly from the surface: add higher-order terms.`,
    pt: `As médias dos tratamentos desviam-se significativamente da superfície: acrescente termos de ordem superior.`,
  },
  glm_no_trials: {
    ru: `Для биномиальной GLM нужна колонка числа испытаний m или постоянное число испытаний.`,
    en: `A binomial GLM needs a column with the number of trials m or a constant number of trials.`,
    pt: `Um GLM binomial precisa de uma coluna com o número de ensaios m ou de um número constante de ensaios.`,
  },
  ordinal_cut_separated: {
    ru: `Проверка пропорциональности, {cuts}: вся группа оказалась по одну сторону порога, поэтому отдельный наклон не оценить (в таблице прочерк). На основную модель это не влияет.`,
    en: `Proportionality check, {cuts}: a whole group lies on one side of the cut, so a separate slope cannot be estimated (a dash in the table). The main model is not affected.`,
    pt: `Verificação da proporcionalidade, {cuts}: um grupo inteiro fica de um só lado do limiar, pelo que não se pode estimar um declive separado (traço na tabela). O modelo principal não é afetado.`,
  },
  glm_confounded: {
    ru: `Фактор полностью совпадает с другими членами модели, отдельно его влияние не оценить: {terms}.`,
    en: `The factor coincides completely with other terms of the model, so its own effect cannot be estimated: {terms}.`,
    pt: `O fator coincide totalmente com outros termos do modelo, pelo que o seu efeito não pode ser estimado: {terms}.`,
  },
  glm_trials_ignored: {
    ru: `Колонка числа испытаний не использована: она нужна только биномиальной модели.`,
    en: `The trials column was not used: only a binomial model needs it.`,
    pt: `A coluna do número de ensaios não foi usada: só o modelo binomial precisa dela.`,
  },
  glm_nothing_selected: {
    ru: `Отбор исключил все члены: ни один не улучшает модель значимо, осталась только константа.`,
    en: `Selection removed every term: none improves the model significantly, only the constant is left.`,
    pt: `A seleção retirou todos os termos: nenhum melhora o modelo de forma significativa, resta só a constante.`,
  },
  glm_bad_response: {
    ru: `Отклик должен быть неотрицательным (и не больше числа испытаний m для биномиальной GLM).`,
    en: `The response must be non-negative (and no larger than the number of trials m for a binomial GLM).`,
    pt: `A resposta tem de ser não negativa (e não maior do que o número de ensaios m num GLM binomial).`,
  },
  glm_non_integer: {
    ru: `Отклик не целый: биномиальная и пуассоновская GLM рассчитаны на счёты.`,
    en: `The response is not integer: binomial and Poisson GLMs are designed for counts.`,
    pt: `A resposta não é inteira: os GLM binomial e de Poisson destinam-se a contagens.`,
  },
  glm_no_terms: {
    ru: `Нужен фактор обработок или ковариата (блок сам по себе не модель).`,
    en: `A treatment factor or a covariate is required (a block alone is not a model).`,
    pt: `É necessário um fator de tratamento ou uma covariável (um bloco por si só não é um modelo).`,
  },
  glm_not_converged: {
    ru: `Итерации IRLS не сошлись: возможно полное разделение (доли 0 или 1 во всей группе). Оценки и SE ненадёжны.`,
    en: `The IRLS iterations did not converge: possibly complete separation (proportions of 0 or 1 in a whole group). Estimates and SEs are unreliable.`,
    pt: `As iterações IRLS não convergiram: possivelmente separação completa (proporções 0 ou 1 num grupo inteiro). As estimativas e os erros padrão não são fiáveis.`,
  },
  glm_binary: {
    ru: `Бинарные данные (m = 1): остаточное отклонение не проверяет сверхдисперсию, φ не оценивается, остатки малоинформативны. По возможности считай успехи на единицу опыта.`,
    en: `Binary data (m = 1): the residual deviance does not test over-dispersion, φ is not estimated and residuals are uninformative. Where possible, count successes per experimental unit.`,
    pt: `Dados binários (m = 1): o desvio residual não testa a sobredispersão, φ não é estimado e os resíduos são pouco informativos. Sempre que possível, conte os sucessos por unidade experimental.`,
  },
  glm_overdispersion: {
    ru: `Сверхдисперсия (остаточное отклонение больше χ²): φ = {phi}; члены проверяются отношением отклонений по F, SE умножены на √φ.`,
    en: `Over-dispersion (residual deviance exceeds χ²): φ = {phi}; terms are tested by deviance ratios with F, SEs are multiplied by √φ.`,
    pt: `Sobredispersão (desvio residual acima de χ²): φ = {phi}; os termos são testados por razões de desvio com F e os erros padrão são multiplicados por √φ.`,
  },
  glm_overdispersion_ignored: {
    ru: `Остаточное отклонение велико (P = {p}), а φ зафиксирован = 1: тесты и SE слишком оптимистичны.`,
    en: `The residual deviance is large (P = {p}) but φ is fixed at 1: tests and SEs are too optimistic.`,
    pt: `O desvio residual é grande (P = {p}) mas φ está fixo em 1: os testes e os erros padrão são demasiado otimistas.`,
  },
  glm_underdispersion: {
    ru: `Оценка φ < 1 (недодисперсия): φ оставлен равным 1, чтобы не завышать значимость.`,
    en: `The estimate of φ is below 1 (under-dispersion): φ is kept at 1 to avoid inflating significance.`,
    pt: `A estimativa de φ é inferior a 1 (subdispersão): φ é mantido em 1 para não inflacionar a significância.`,
  },
  glm_dose_unavailable: {
    ru: `Доза для заданной вероятности считается только для биномиальной модели с ковариатой без фактора неадекватности.`,
    en: `The dose for a given probability is computed only for a binomial model with a covariate and no lack-of-fit factor.`,
    pt: `A dose para uma probabilidade dada só é calculada num modelo binomial com covariável e sem fator de falta de ajustamento.`,
  },
  glm_dose_nonparallel: {
    ru: `Наклоны по ковариате различаются между группами: одна доза (LD50) не описывает различия групп.`,
    en: `The covariate slopes differ between groups: a single dose (LD50) does not capture the differences between groups.`,
    pt: `Os declives da covariável diferem entre grupos: uma única dose (DL50) não descreve as diferenças entre grupos.`,
  },
  glm_bad_exposure: {
    ru: `Экспозиция (смещение log e) — только для модели со связью log (счёты, гамма, Твиди) и только положительная.`,
    en: `Exposure (log e offset) applies only to models with a log link (counts, gamma, Tweedie) and must be positive.`,
    pt: `A exposição (desvio log e) aplica-se apenas a modelos com ligação log (contagens, gama, Tweedie) e tem de ser positiva.`,
  },
  glm_positive_response: {
    ru: `Для гамма- и обратной гауссовской GLM отклик должен быть > 0 (нулей: {zeros}). Отклик с настоящими нулями — Твиди.`,
    en: `Gamma and inverse Gaussian GLMs need a response > 0 (zeros: {zeros}). For a response with true zeros use Tweedie.`,
    pt: `As GLM gama e gaussiana inversa exigem resposta > 0 (zeros: {zeros}). Para resposta com zeros verdadeiros use Tweedie.`,
  },
  glm_tweedie_no_zeros: {
    ru: `Нулей нет: Твиди не нужно — гамма-GLM проще и даёт то же.`,
    en: `There are no zeros: Tweedie is not needed — a gamma GLM is simpler and gives the same.`,
    pt: `Não há zeros: Tweedie não é necessário — uma GLM gama é mais simples e dá o mesmo.`,
  },
  glm_tweedie_zeros: {
    ru: `Нулей: {zeros}. Твиди считает их настоящими нулями (нет организмов, нет урожая). Значения ниже предела обнаружения — цензурирование, а не Твиди.`,
    en: `Zeros: {zeros}. Tweedie treats them as true zeros (no organisms, no yield). Values below a detection limit are censoring, not Tweedie.`,
    pt: `Zeros: {zeros}. Tweedie trata-os como zeros verdadeiros (sem organismos, sem produção). Valores abaixo do limite de deteção são censura, não Tweedie.`,
  },
  glm_tweedie_profile_failed: {
    ru: `Профиль правдоподобия по p не построен: взято p = 1.5; задайте p вручную.`,
    en: `The likelihood profile over p could not be built: p = 1.5 was used; set p manually.`,
    pt: `Não foi possível construir o perfil de verosimilhança em p: usou-se p = 1.5; defina p manualmente.`,
  },
  glm_tweedie_dropped: {
    ru: `Точек профиля без конечного правдоподобия: {n} (ряд плотности не сошёлся) — отброшены.`,
    en: `Profile points without a finite likelihood: {n} (the density series did not converge) — dropped.`,
    pt: `Pontos do perfil sem verosimilhança finita: {n} (a série da densidade não convergiu) — descartados.`,
  },
  glm_tweedie_edge: {
    ru: `Максимум профиля на краю сетки (p = {p}): данные ближе к Пуассону (p → 1) или к гамме (p → 2); проверьте выбор распределения.`,
    en: `The profile maximum is at the grid edge (p = {p}): the data are closer to Poisson (p → 1) or gamma (p → 2); check the choice of distribution.`,
    pt: `O máximo do perfil está no limite da grelha (p = {p}): os dados estão mais próximos de Poisson (p → 1) ou da gama (p → 2); verifique a distribuição.`,
  },
  glm_phi_estimated: {
    ru: `Для непрерывного отклика φ — параметр масштаба и оценивается всегда (по Пирсону).`,
    en: `For a continuous response φ is a scale parameter and is always estimated (Pearson).`,
    pt: `Para resposta contínua φ é um parâmetro de escala e é sempre estimado (Pearson).`,
  },
  glm_link_failed: {
    ru: `Связь {link} даёт предсказания μ ≤ 0 или подгонка не сходится: выберите связь log.`,
    en: `The {link} link gives predictions μ ≤ 0 or the fit does not converge: choose the log link.`,
    pt: `A ligação {link} dá previsões μ ≤ 0 ou o ajuste não converge: escolha a ligação log.`,
  },
  glm_taylor_mismatch: {
    ru: `Закон Тейлора: наклон lg s² по lg ȳ = {slope} (95 % ДИ {lower}–{upper}), а модель предполагает {power}. Наклон ≈ 1 — счёты, ≈ 2 — гамма, ≈ 3 — обратное гауссовское.`,
    en: `Taylor's power law: slope of log s² on log ȳ = {slope} (95% CI {lower}–{upper}), while the model assumes {power}. Slope ≈ 1 — counts, ≈ 2 — gamma, ≈ 3 — inverse Gaussian.`,
    pt: `Lei de Taylor: declive de log s² em log ȳ = {slope} (IC 95 % {lower}–{upper}), mas o modelo assume {power}. Declive ≈ 1 — contagens, ≈ 2 — gama, ≈ 3 — gaussiana inversa.`,
  },
  contingency_small_expected: {
    ru: `Ожидаемые частоты малы ({share} ячеек < 5): χ² ненадёжен; для 2 × 2 смотрите точный тест Фишера, иначе объедините уровни.`,
    en: `Expected frequencies are small ({share} of cells < 5): χ² is unreliable; for 2 × 2 use Fisher's exact test, otherwise merge levels.`,
    pt: `As frequências esperadas são pequenas ({share} das células < 5): o χ² não é fiável; para 2 × 2 use o teste exato de Fisher, caso contrário junte níveis.`,
  },
  prop_small_expected: {
    ru: `Ожидаемая частота в одной из ячеек меньше 5: приближение ненадёжно, смотрите точный тест Фишера (P = {p}).`,
    en: `An expected frequency is below 5 in one of the cells: the approximation is unreliable, see Fisher's exact test (P = {p}).`,
    pt: `Uma frequência esperada é inferior a 5 numa das células: a aproximação não é fiável, veja o teste exato de Fisher (P = {p}).`,
  },
  contingency_too_small: {
    ru: `Нужно не меньше 2 уровней в каждой классификации.`,
    en: `Each classification needs at least 2 levels.`,
    pt: `Cada classificação precisa de pelo menos 2 níveis.`,
  },
  ordinal_two_categories: {
    ru: `Нужно не меньше 3 упорядоченных категорий; для двух — биномиальная GLM.`,
    en: `At least 3 ordered categories are needed; for two use a binomial GLM.`,
    pt: `São necessárias pelo menos 3 categorias ordenadas; para duas use um GLM binomial.`,
  },
  ordinal_not_identifiable: {
    ru: `Параметры модели не оцениваются: вероятно, есть пустая или очень редкая категория отклика либо полное разделение. Объедините соседние категории или уберите фактор, который полностью разделяет их.`,
    en: `The model parameters cannot be estimated: there is probably an empty or very rare response category, or complete separation. Merge adjacent categories or remove the factor that separates them completely.`,
    pt: `Os parâmetros do modelo não podem ser estimados: provavelmente há uma categoria de resposta vazia ou muito rara, ou separação completa. Junte categorias adjacentes ou retire o fator que as separa completamente.`,
  },
  ordinal_not_converged: {
    ru: `Оптимизация не сошлась: возможно полное разделение категорий. Оценки ненадёжны.`,
    en: `The optimisation did not converge: possibly complete separation of categories. Estimates are unreliable.`,
    pt: `A otimização não convergiu: possivelmente separação completa das categorias. As estimativas não são fiáveis.`,
  },
  count_not_converged: {
    ru: `Оптимизация не сошлась или ковариация не определена: оценки ненадёжны (мало ненулевых счётов или избыточная модель).`,
    en: `The optimisation did not converge or the covariance is undefined: estimates are unreliable (few non-zero counts or an over-parameterised model).`,
    pt: `A otimização não convergiu ou a covariância não está definida: as estimativas não são fiáveis (poucas contagens não nulas ou modelo sobreparametrizado).`,
  },
  count_fit_failed: {
    ru: `Модель не подгоняется: разброс ненулевых счётов не больше пуассоновского (α → 0) или их слишком мало. Возьмите модель проще: ZIP или NB.`,
    en: `The model cannot be fitted: the non-zero counts vary no more than Poisson (α → 0), or there are too few of them. Use a simpler model: ZIP or NB.`,
    pt: `O modelo não se ajusta: as contagens não nulas variam tanto como numa Poisson (α → 0) ou são poucas demais. Use um modelo mais simples: ZIP ou NB.`,
  },
  count_no_zero_inflation: {
    ru: `Доля структурных нулей π → 0: нулевого раздувания нет, используйте модель без него.`,
    en: `The share of structural zeros π → 0: there is no zero inflation, use the model without it.`,
    pt: `A proporção de zeros estruturais π → 0: não há inflação de zeros, use o modelo sem ela.`,
  },
  count_poisson_sufficient: {
    ru: `Пуассоновская модель не хуже (LR = {lr}, P = {p}): дополнительный параметр не нужен.`,
    en: `The Poisson model is no worse (LR = {lr}, P = {p}): the extra parameter is not needed.`,
    pt: `O modelo de Poisson não é pior (LR = {lr}, P = {p}): o parâmetro adicional não é necessário.`,
  },
  sampling_low_df: {
    ru: `Схемы {schemes}: меньше 10 остаточных df в страте вариантов — мощность мала; добавьте блоки или варианты (правило 10–20 df).`,
    en: `Schemes {schemes}: fewer than 10 residual df in the treatment stratum — power is low; add blocks or treatments (10–20 df rule).`,
    pt: `Esquemas {schemes}: menos de 10 gl residuais no estrato dos tratamentos — a potência é baixa; acrescente blocos ou tratamentos (regra 10–20 gl).`,
  },
  plan_invalid: {
    ru: `Проверьте вход: не меньше 2 вариантов (латинский квадрат — 3), δ > 0, целевая мощность в (0, 1).`,
    en: `Check the input: at least 2 treatments (Latin square — 3), δ > 0, target power in (0, 1).`,
    pt: `Verifique os dados: pelo menos 2 tratamentos (quadrado latino — 3), δ > 0, potência pretendida em (0, 1).`,
  },
  plan_no_variation: {
    ru: `Задайте фоновую вариацию больше нуля; для %CV нужно и ожидаемое среднее больше нуля.`,
    en: `Enter a background variation above zero; %CV also needs an expected mean above zero.`,
    pt: `Indique uma variação residual acima de zero; o %CV também precisa de uma média esperada acima de zero.`,
  },
  batch_response_failed: {
    ru: `«{response}»: метод не посчитал — строка пустая. {reason}`,
    en: `“{response}”: the method could not compute — the row is empty. {reason}`,
    pt: `«{response}»: o método não calculou — a linha fica vazia. {reason}`,
  },
  cv_train_degenerate: {
    ru: `Обучающих частей, где x не меняется (или переменные совпадают): {bad} из {folds}. Прогноз по ним не определён: выберите другую схему или добавьте строки с другими значениями.`,
    en: `In {bad} of {folds} training parts x does not vary (or the variables coincide). Their predictions are undefined: choose another scheme or add rows with other values.`,
    pt: `Em {bad} de {folds} partes de treino x não varia (ou as variáveis coincidem). As previsões não estão definidas: escolha outro esquema ou acrescente linhas com outros valores.`,
  },
  reserved_name: {
    ru: `Колонка фактора называется «{column}» — так же, как строка таблицы анализа, и их числа смешались бы. Переименуйте колонку в файле.`,
    en: `The factor column is named “{column}”, like a row of the analysis table, so their numbers would be mixed up. Rename the column in the file.`,
    pt: `A coluna do fator chama-se «{column}», como uma linha da tabela da análise, e os números misturar-se-iam. Mude o nome da coluna no ficheiro.`,
  },
  batch_not_multivariate: {
    ru: `{m} отдельных тестов не заменяют совместного анализа откликов: корреляции между откликами не учтены (MANOVA).`,
    en: `{m} separate tests do not replace a joint analysis of the responses: correlations between responses are ignored (MANOVA).`,
    pt: `{m} testes separados não substituem uma análise conjunta das respostas: as correlações entre respostas são ignoradas (MANOVA).`,
  },
  batch_kw_dunn: {
    ru: `После Краскела–Уоллиса буквы — по тесту Данна (поправка Холма на число пар), размер эффекта — ε².`,
    en: `After Kruskal–Wallis the letters come from Dunn's test (Holm correction for the number of pairs), the effect size is ε².`,
    pt: `Após Kruskal–Wallis as letras vêm do teste de Dunn (correção de Holm para o número de pares), o tamanho do efeito é ε².`,
  },
  batch_sk_needs_f: {
    ru: `Скотт–Нотт опирается на общий s² модели: он доступен для классического F и для блоков; буквы — по процедуре теста.`,
    en: `Scott–Knott relies on the model's common s²: it is available for the classical F and for blocks; the letters follow the test's procedure.`,
    pt: `O Scott–Knott assenta no s² comum do modelo: está disponível para o F clássico e para blocos; as letras seguem o procedimento do teste.`,
  },
  batch_two_reml: {
    ru: `Не каждое сочетание факторов есть в каждом блоке ровно один раз. Для этих откликов взята смешанная модель с теми же блоками: {responses}.`,
    en: `Not every factor combination occurs exactly once in every block. These responses use a mixed model with the same blocks: {responses}.`,
    pt: `Nem todas as combinações dos fatores ocorrem exatamente uma vez em cada bloco. Estas respostas usam um modelo misto com os mesmos blocos: {responses}.`,
  },
  batch_two_needs_f: {
    ru: `Краскел–Уоллис не проверяет взаимодействие двух факторов. Посчитан F двухфакторной модели.`,
    en: `Kruskal–Wallis does not test the interaction of two factors. The F of the two-factor model was computed.`,
    pt: `O Kruskal–Wallis não testa a interação de dois fatores. Foi calculado o F do modelo com dois fatores.`,
  },
  batch_two_pairs: {
    ru: `С двумя факторами буквы — по Тьюки, а не по Скотту–Нотту.`,
    en: `With two factors the letters follow Tukey, not Scott–Knott.`,
    pt: `Com dois fatores as letras seguem Tukey e não Scott–Knott.`,
  },
  batch_whole_needs_b: {
    ru: `Крупные делянки не учтены: они нужны только вместе со вторым фактором.`,
    en: `Whole plots were ignored: they matter only together with a second factor.`,
    pt: `As parcelas principais foram ignoradas: só contam em conjunto com um segundo fator.`,
  },
  batch_no_responses: {
    ru: `Нет числовых откликов для сравнения.`,
    en: `No numeric responses to compare.`,
    pt: `Não há respostas numéricas para comparar.`,
  },
  pca_few_variables: {
    ru: `Нужно хотя бы 2 числовые колонки.`,
    en: `At least 2 numeric columns are needed.`,
    pt: `São precisas pelo menos 2 colunas numéricas.`,
  },
  pca_few_rows: {
    ru: `Полных строк {n}: нужно хотя бы 3.`,
    en: `Complete rows: {n}; at least 3 are needed.`,
    pt: `Linhas completas: {n}; são precisas pelo menos 3.`,
  },
  pca_wide: {
    ru: `Строк ({n}) не больше, чем колонок ({p}): компонент не больше {n} − 1, оценки нагрузок неустойчивы.`,
    en: `Rows ({n}) are not more than columns ({p}): at most {n} − 1 components, loading estimates are unstable.`,
    pt: `As linhas ({n}) não são mais do que as colunas ({p}): no máximo {n} − 1 componentes, as estimativas das cargas são instáveis.`,
  },
  pca_constant: {
    ru: `Постоянные колонки: {columns}.`,
    en: `Constant columns: {columns}.`,
    pt: `Colunas constantes: {columns}.`,
  },
  manova_few_responses: {
    ru: `Нужно хотя бы 2 отклика.`,
    en: `At least 2 responses are needed.`,
    pt: `São precisas pelo menos 2 respostas.`,
  },
  manova_one_group: {
    ru: `Нужно хотя бы 2 группы.`,
    en: `At least 2 groups are needed.`,
    pt: `São precisos pelo menos 2 grupos.`,
  },
  manova_few_df: {
    ru: `Остаточных df ({df}) меньше числа откликов ({p}): матрица ошибок вырождена.`,
    en: `Residual df ({df}) are fewer than responses ({p}): the error matrix is singular.`,
    pt: `Os gl residuais ({df}) são menos do que as respostas ({p}): a matriz de erro é singular.`,
  },
  manova_box_skipped: {
    ru: `Тест Бокса не считается: в группе {n} строк при {p} откликах (нужно больше строк, чем откликов).`,
    en: `Box's test is not computed: a group has {n} rows for {p} responses (more rows than responses are needed).`,
    pt: `O teste de Box não é calculado: um grupo tem {n} linhas para {p} respostas (são precisas mais linhas do que respostas).`,
  },
  manova_box_unequal: {
    ru: `Тест Бокса: ковариационные матрицы групп различаются (P < {alpha}). Поэтому основная статистика — Пиллаи: она устойчивее остальных; Бокс очень чувствителен при большом n и к ненормальности.`,
    en: `Box's test: the covariance matrices of the groups differ (P < {alpha}). This is why Pillai is the primary statistic: it is more robust than the others; Box's test is very sensitive with large n and to non-normality.`,
    pt: `Teste de Box: as matrizes de covariância dos grupos diferem (P < {alpha}). Por isso a estatística principal é Pillai: é mais robusta do que as outras; o teste de Box é muito sensível com n grande e à não normalidade.`,
  },
  lda_few_responses: {
    ru: `Нужно хотя бы 2 отклика.`,
    en: `At least 2 responses are needed.`,
    pt: `São precisas pelo menos 2 respostas.`,
  },
  lda_small_groups: {
    ru: `Нужно хотя бы 2 группы по 2 строки.`,
    en: `At least 2 groups of 2 rows are needed.`,
    pt: `São precisos pelo menos 2 grupos de 2 linhas.`,
  },
  lda_singular: {
    ru: `Внутригрупповая матрица вырождена: строк {n}, откликов {p} (или отклики линейно связаны).`,
    en: `The within-group matrix is singular: {n} rows, {p} responses (or the responses are linearly related).`,
    pt: `A matriz dentro dos grupos é singular: {n} linhas, {p} respostas (ou as respostas estão linearmente relacionadas).`,
  },
  cluster_no_columns: {
    ru: `Нет числовых колонок.`,
    en: `No numeric columns.`,
    pt: `Não há colunas numéricas.`,
  },
  cluster_size: {
    ru: `Объектов {n}: нужно от 3 до {max}.`,
    en: `{n} objects: from 3 to {max} are needed.`,
    pt: `{n} objetos: são precisos de 3 a {max}.`,
  },
  cluster_constant: {
    ru: `Все колонки постоянны: различать объекты не по чему.`,
    en: `All columns are constant: there is nothing to tell the objects apart by.`,
    pt: `Todas as colunas são constantes: não há nada para distinguir os objetos.`,
  },
  cluster_constant_dropped: {
    ru: `Постоянные колонки исключены из расстояния: {columns}.`,
    en: `Constant columns are left out of the distance: {columns}.`,
    pt: `As colunas constantes ficam fora da distância: {columns}.`,
  },
  cluster_means_by_label: {
    ru: `Метки повторяются: кластеризуются средние по метке ({objects} объектов из {rows} строк).`,
    en: `Labels repeat: the means by label are clustered ({objects} objects from {rows} rows).`,
    pt: `Os rótulos repetem-se: agrupam-se as médias por rótulo ({objects} objetos de {rows} linhas).`,
  },
  cluster_group_varies: {
    ru: `Группа меняется внутри метки: сравнение с группами не делается.`,
    en: `The group changes within a label: no comparison with groups is made.`,
    pt: `O grupo muda dentro de um rótulo: não se faz a comparação com grupos.`,
  },
  split_power_not_reached: {
    ru: `Целевая мощность не достигнута до m = {n_max} для сравнений: {which}.`,
    en: `The target power is not reached up to m = {n_max} for the comparisons: {which}.`,
    pt: `A potência pretendida não é atingida até m = {n_max} para as comparações: {which}.`,
  },
  split_few_wp_df: {
    ru: `У главного фактора A при m = {m} всего {df} df делянок: s² делянок оценится неточно (правило 10–20 df).`,
    en: `Main factor A has only {df} main-plot df at m = {m}: the main-plot s² will be estimated imprecisely (10–20 df rule).`,
    pt: `O fator principal A tem só {df} gl de parcelas com m = {m}: o s² das parcelas será estimado com pouca precisão (regra de 10–20 gl).`,
  },
  plan_worst_unreached: {
    ru: `При неблагоприятной вариации цель не достигается до n = {n_max}.`,
    en: `With the unfavorable variation the target is not reached up to n = {n_max}.`,
    pt: `Com a variação desfavorável o objetivo não é atingido até n = {n_max}.`,
  },
  sampling_many_df: {
    ru: `Схемы {schemes}: больше 20 остаточных df и мощность не ниже 80 % — проверьте схему с меньшим числом блоков: выше 20 df точность s² растёт мало (Welham, стр. 521).`,
    en: `Schemes {schemes}: more than 20 residual df and power of at least 80% — check a scheme with fewer blocks: above 20 df the precision of s² grows little (Welham, p. 521).`,
    pt: `Esquemas {schemes}: mais de 20 gl residuais e potência de pelo menos 80 % — verifique um esquema com menos blocos: acima de 20 gl a precisão de s² cresce pouco (Welham, p. 521).`,
  },
  trig_period_bound: {
    ru: `Оценка периода на границе поиска [ω₀/2; 2ω₀]: задайте другое начальное значение периода.`,
    en: `The period estimate lies on the search boundary [ω₀/2; 2ω₀]: give a different starting period.`,
    pt: `A estimativa do período está no limite da pesquisa [ω₀/2; 2ω₀]: indique outro período inicial.`,
  },
  curve_design_too_small: {
    ru: `Нужно не меньше 3 уровней x и наблюдений больше, чем параметров.`,
    en: `At least 3 levels of x and more observations than parameters are required.`,
    pt: `São necessários pelo menos 3 níveis de x e mais observações do que parâmetros.`,
  },
  smooth_bad_size: {
    ru: `Для сглаживающего сплайна нужно от 5 до 500 различных значений x.`,
    en: `A smoothing spline needs between 5 and 500 distinct x values.`,
    pt: `Um spline de suavização precisa de 5 a 500 valores distintos de x.`,
  },
  smooth_lambda_capped: {
    ru: `λ уменьшен до {cap}: при большем штрафе кривая уже совпадает с прямой МНК.`,
    en: `λ was reduced to {cap}: with a larger penalty the curve already equals the least-squares line.`,
    pt: `λ foi reduzido para {cap}: com uma penalização maior a curva já coincide com a reta de mínimos quadrados.`,
  },
  loess_descriptive: {
    ru: `Loess — описательная кривая: SE и тесты не вычисляются.`,
    en: `Loess is a descriptive curve: SEs and tests are not computed.`,
    pt: `O loess é uma curva descritiva: os erros padrão e testes não são calculados.`,
  },
  glmm_experimental: {
    ru: `Экспериментальный движок, оценки приближённые (Лаплас/квадратура), для ответственных решений сверяйте с R/GenStat.`,
    en: `Experimental engine, estimates are approximate (Laplace/quadrature); for important decisions check against R/GenStat.`,
    pt: `Motor experimental, estimativas aproximadas (Laplace/quadratura); para decisões importantes confirme com R/GenStat.`,
  },
  glmm_not_converged: {
    ru: `Оптимизация GLMM не сошлась: оценки ненадёжны.`,
    en: `The GLMM optimisation did not converge: estimates are unreliable.`,
    pt: `A otimização do GLMM não convergiu: as estimativas não são fiáveis.`,
  },
  glmm_boundary: {
    ru: `Дисперсия случайного члена ≈ 0 (на границе): по этому члену модель сводится к обычной GLM.`,
    en: `The variance of a random term is ≈ 0 (on the boundary): for that term the model reduces to an ordinary GLM.`,
    pt: `A variância de um termo aleatório é ≈ 0 (na fronteira): para esse termo o modelo reduz-se a um GLM comum.`,
  },
  glmm_overdispersion: {
    ru: `Сверхдисперсия: χ² Пирсона / df = {ratio}; добавьте случайный фактор «наблюдение» (номер строки).`,
    en: `Over-dispersion: Pearson χ² / df = {ratio}; add an observation-level random factor (row number).`,
    pt: `Sobredispersão: χ² de Pearson / gl = {ratio}; acrescente um fator aleatório ao nível da observação (número da linha).`,
  },
  glmm_agq_single_factor: {
    ru: `Квадратура — только для одного случайного фактора; использована аппроксимация Лапласа.`,
    en: `Quadrature is available only for one random factor; the Laplace approximation was used.`,
    pt: `A quadratura só está disponível para um fator aleatório; foi usada a aproximação de Laplace.`,
  },
  glmm_too_large: {
    ru: `Слишком большая задача для браузера: n ≤ {n}, уровней случайных членов ≤ {q}.`,
    en: `The problem is too large for the browser: n ≤ {n}, random-term levels ≤ {q}.`,
    pt: `O problema é demasiado grande para o navegador: n ≤ {n}, níveis dos termos aleatórios ≤ {q}.`,
  },
  glmm_random_levels: {
    ru: `У случайного фактора должно быть не меньше 2 уровней.`,
    en: `A random factor must have at least 2 levels.`,
    pt: `Um fator aleatório deve ter pelo menos 2 níveis.`,
  },
  glmm_few_levels: {
    ru: `У случайного фактора меньше {k} уровней: его дисперсия оценивается ненадёжно; возможно, лучше фиксированный фактор.`,
    en: `A random factor has fewer than {k} levels: its variance is poorly estimated; a fixed factor may be better.`,
    pt: `Um fator aleatório tem menos de {k} níveis: a sua variância é mal estimada; talvez seja melhor um fator fixo.`,
  },
  glmm_hessian: {
    ru: `Численный гессиан не положительно определён: SE и P взяты при фиксированных дисперсиях случайных членов и могут быть занижены.`,
    en: `The numerical Hessian is not positive definite: SE and P are taken with the random-term variances held fixed and may be too small.`,
    pt: `O hessiano numérico não é definido positivo: os EP e P são calculados com as variâncias dos termos aleatórios fixas e podem estar subestimados.`,
  },
  glmm_predictions_b0: {
    ru: `Предсказания и сравнения — для «типичной» группы (b = 0), а не средние по популяции групп.`,
    en: `Predictions and comparisons refer to a "typical" group (b = 0), not to population-averaged means.`,
    pt: `As previsões e comparações referem-se a um grupo «típico» (b = 0), não a médias populacionais.`,
  },
  glm_label_levels: {
    ru: `Отклик-метки: для доли нужны ровно две метки, найдено {k}: {levels}.`,
    en: `Label response: a proportion needs exactly two labels, found {k}: {levels}.`,
    pt: `Resposta com rótulos: uma proporção precisa de exatamente dois rótulos, encontrados {k}: {levels}.`,
  },
  glm_label_binary_only: {
    ru: `Отклик-метки («да/нет») — только для биномиальной модели без колонки испытаний (m = 1).`,
    en: `A label response (“yes/no”) is only for the binomial model without a trials column (m = 1).`,
    pt: `Uma resposta com rótulos («sim/não») só serve para o modelo binomial sem coluna de ensaios (m = 1).`,
  },
  prop_success_chosen: {
    ru: `«Успех» — уровень «{level}» (задайте явно в параметре, если нужен другой).`,
    en: `“Success” is level “{level}” (set it explicitly if you need another one).`,
    pt: `«Sucesso» é o nível «{level}» (defina-o explicitamente se precisar de outro).`,
  },
  prop_unknown_success: {
    ru: `Уровня «{level}» нет в данных.`,
    en: `Level “{level}” is not in the data.`,
    pt: `O nível «{level}» não existe nos dados.`,
  },
  prop_bad_counts: {
    ru: `Нужны целые неотрицательные частоты.`,
    en: `Whole non-negative counts are needed.`,
    pt: `São necessárias frequências inteiras não negativas.`,
  },
  prop_two_groups: {
    ru: `Нужно ровно 2 группы, найдено {k}.`,
    en: `Exactly 2 groups are needed, found {k}.`,
    pt: `São necessários exatamente 2 grupos, encontrados {k}.`,
  },
  mcnemar_levels: {
    ru: `Нужен бинарный исход: найдено уровней {k}.`,
    en: `A binary outcome is needed: found {k} levels.`,
    pt: `É necessário um resultado binário: encontrados {k} níveis.`,
  },
  mcnemar_no_discordant: {
    ru: `Нет несогласных пар: изменений нет, P = 1.`,
    en: `No discordant pairs: nothing changed, P = 1.`,
    pt: `Não há pares discordantes: nada mudou, P = 1.`,
  },
  gof_empty: {
    ru: `Нет наблюдений или частоты отрицательны.`,
    en: `There are no observations, or the frequencies are negative.`,
    pt: `Não há observações, ou as frequências são negativas.`,
  },
  gof_one_category: {
    ru: `Нужно ≥ 2 категорий.`,
    en: `At least 2 categories are needed.`,
    pt: `São necessárias ≥ 2 categorias.`,
  },
  gof_unknown_levels: {
    ru: `Нет доли H0 для уровней: {levels}.`,
    en: `No H0 proportion for levels: {levels}.`,
    pt: `Sem proporção H0 para os níveis: {levels}.`,
  },
  gof_normalized: {
    ru: `Доли H0 в сумме дают {total}: нормированы к 1.`,
    en: `The H0 proportions sum to {total}: normalized to 1.`,
    pt: `As proporções H0 somam {total}: normalizadas para 1.`,
  },
  gof_small_expected: {
    ru: `Ожидаемые частоты < 5: {levels}. χ² ненадёжен — объедините категории по смыслу или увеличьте выборку; при двух категориях — точный биномиальный P.`,
    en: `Expected counts < 5: {levels}. χ² is unreliable — merge categories meaningfully or enlarge the sample; with two categories use the exact binomial P.`,
    pt: `Frequências esperadas < 5: {levels}. O χ² não é fiável — junte categorias com sentido ou aumente a amostra; com duas categorias use o P binomial exato.`,
  },
  simple_empty_cell: {
    ru: `Есть пустые ячейки A × B (не хватает: {missing}): простые эффекты не сравнимы между уровнями.`,
    en: `Some A × B cells are empty (missing: {missing}): simple effects are not comparable across levels.`,
    pt: `Há células A × B vazias (em falta: {missing}): os efeitos simples não são comparáveis entre níveis.`,
  },
  rm_incomplete_subjects: {
    ru: `Исключено субъектов с пропусками: {dropped}. При пропусках используйте mixed_model (Welham, гл. 16) — он не требует полных данных.`,
    en: `Subjects with missing values excluded: {dropped}. With missing data use mixed_model (Welham, ch. 16), which does not need complete data.`,
    pt: `Sujeitos com valores em falta excluídos: {dropped}. Com dados em falta use mixed_model (Welham, cap. 16), que não exige dados completos.`,
  },
  friedman_all_tied: {
    ru: `У каждого субъекта все условия равны: ранги не различаются.`,
    en: `Every subject has equal values in all conditions: the ranks do not differ.`,
    pt: `Cada sujeito tem valores iguais em todas as condições: os postos não diferem.`,
  },
  friedman_two_conditions: {
    ru: `Два условия: критерий Фридмана равносилен знаковому тесту; мощнее знаково-ранговый тест Уилкоксона (wilcoxon).`,
    en: `Two conditions: the Friedman test is equivalent to the sign test; the Wilcoxon signed-rank test (wilcoxon) is more powerful.`,
    pt: `Duas condições: o teste de Friedman equivale ao teste dos sinais; o teste de postos sinalizados de Wilcoxon (wilcoxon) é mais potente.`,
  },
  friedman_small_n: {
    ru: `Субъектов меньше 10: χ²-приближение грубое, опирайтесь на F Имана–Давенпорта.`,
    en: `Fewer than 10 subjects: the χ² approximation is rough; rely on the Iman–Davenport F.`,
    pt: `Menos de 10 sujeitos: a aproximação χ² é grosseira; use o F de Iman–Davenport.`,
  },
  wilcoxon_all_zero: {
    ru: `Все значения равны μ₀: ненулевых разностей нет, тест не определён.`,
    en: `All values equal μ₀: there are no nonzero differences, the test is undefined.`,
    pt: `Todos os valores são iguais a μ₀: não há diferenças não nulas, o teste não está definido.`,
  },
  spearman_small_n: {
    ru: `Пар меньше 10: P точный — перебором всех {n}! перестановок рангов.`,
    en: `Fewer than 10 pairs: the P is exact — over all {n}! permutations of the ranks.`,
    pt: `Menos de 10 pares: o P é exato — sobre todas as {n}! permutações dos postos.`,
  },
  spearman_ties: {
    ru: `Есть совпадения: ρ посчитан как r Пирсона по средним рангам; формула 1 − 6ΣD²/(n(n² − 1)) в этом случае лишь приближение.`,
    en: `There are ties: ρ is computed as the Pearson r of mid-ranks; the formula 1 − 6ΣD²/(n(n² − 1)) is then only an approximation.`,
    pt: `Há empates: ρ é calculado como r de Pearson dos postos médios; a fórmula 1 − 6ΣD²/(n(n² − 1)) é então só uma aproximação.`,
  },
  correlation_monotonic_only: {
    ru: `ρ измеряет монотонную связь (растёт ли y вместе с x), не обязательно линейную; корреляция не означает причинности.`,
    en: `ρ measures a monotonic association (whether y rises with x), not necessarily a linear one; correlation does not imply causation.`,
    pt: `ρ mede uma associação monótona (se y cresce com x), não necessariamente linear; correlação não implica causalidade.`,
  },
  rm_two_conditions: {
    ru: `Два условия: сферичность выполняется всегда (одна разность), ε = 1, тест Маучли не нужен. Анализ равносилен парному t-тесту.`,
    en: `Two conditions: sphericity always holds (a single difference), ε = 1, Mauchly's test is not needed. The analysis is equivalent to a paired t-test.`,
    pt: `Duas condições: a esfericidade verifica-se sempre (uma só diferença), ε = 1, o teste de Mauchly não é necessário. A análise equivale a um teste t emparelhado.`,
  },
  rm_sphericity_conflict: {
    ru: `Вывод зависит от сферичности: обычный P = {p}, с поправкой Гринхауса–Гейссера P = {p_gg} (α = {alpha}). Сравните также блок парных t с поправкой Холма.`,
    en: `The conclusion depends on sphericity: uncorrected P = {p}, Greenhouse–Geisser P = {p_gg} (α = {alpha}). Compare also the block of paired t-tests with Holm's correction.`,
    pt: `A conclusão depende da esfericidade: P sem correção = {p}, com correção de Greenhouse–Geisser P = {p_gg} (α = {alpha}). Compare também o bloco de testes t emparelhados com correção de Holm.`,
  },
  rm_mauchly_undefined: {
    ru: `Тест Маучли не определён: субъектов слишком мало или ковариация разностей вырождена. Поправки ε посчитаны.`,
    en: `Mauchly's test is undefined: too few subjects or a singular covariance of differences. The ε corrections are computed.`,
    pt: `O teste de Mauchly não está definido: poucos sujeitos ou covariância das diferenças singular. As correções ε foram calculadas.`,
  },
  rm_zero_error: {
    ru: `MS_error = 0: все субъекты меняются одинаково, F не определён.`,
    en: `MS_error = 0: all subjects change identically, F is undefined.`,
    pt: `MS_error = 0: todos os sujeitos variam de forma idêntica, F não está definido.`,
  },
  scheffe_zero_variance: {
    ru: `Внутри групп нет разброса: MS_within = 0, сравнения не определены.`,
    en: `There is no spread within groups: MS_within = 0, comparisons are undefined.`,
    pt: `Não há dispersão dentro dos grupos: MS_within = 0, as comparações não estão definidas.`,
  },
  welch_zero_variance: {
    ru: `В одной из групп все значения одинаковы: веса Уэлча не определены.`,
    en: `All values in one of the groups are identical: Welch weights are undefined.`,
    pt: `Todos os valores de um dos grupos são iguais: os pesos de Welch não estão definidos.`,
  },
  group_n_too_small: {
    ru: `В части групп меньше 2 наблюдений: SD, SE и форма распределения для них не считаются.`,
    en: `Some groups have fewer than 2 observations: their SD, SE and shape are not computed.`,
    pt: `Alguns grupos têm menos de 2 observações: o DP, o EP e a forma não são calculados.`,
  },
  freq_empty: {
    ru: `Нет значений, или частоты отрицательны либо все нулевые.`,
    en: `There are no values, or the frequencies are negative or all zero.`,
    pt: `Não há valores, ou as frequências são negativas ou todas nulas.`,
  },
  freq_not_numeric: {
    ru: `Колонка содержит нечисловые значения: выберите тип «категории» или «авто».`,
    en: `The column contains non-numeric values: choose the "categorical" or "auto" type.`,
    pt: `A coluna contém valores não numéricos: escolha o tipo «categórica» ou «auto».`,
  },
  freq_unknown_levels: {
    ru: `Значения вне заданного порядка уровней: {levels}. Добавьте их в порядок или исправьте записи.`,
    en: `Values outside the given level order: {levels}. Add them to the order or correct the records.`,
    pt: `Valores fora da ordem de níveis indicada: {levels}. Acrescente-os à ordem ou corrija os registos.`,
  },
  freq_nominal: {
    ru: `Порядок уровней не задан: данные считаются номинальными — накопленные частоты и медианный класс не считаются (Witte, стр. 32).`,
    en: `No level order given: the data are treated as nominal — cumulative frequencies and the median class are not computed (Witte, p. 32).`,
    pt: `Ordem dos níveis não indicada: os dados são tratados como nominais — frequências acumuladas e classe mediana não são calculadas (Witte, p. 32).`,
  },
  freq_many_classes: {
    ru: `Категорий {k}: колонка похожа на идентификаторы или на количественную переменную.`,
    en: `{k} categories: the column looks like identifiers or a quantitative variable.`,
    pt: `{k} categorias: a coluna parece conter identificadores ou uma variável quantitativa.`,
  },
  freq_too_many_classes: {
    ru: `Больше {k} классов: увеличьте ширину класса или единицу измерения.`,
    en: `More than {k} classes: increase the class width or the unit of measurement.`,
    pt: `Mais de {k} classes: aumente a largura da classe ou a unidade de medida.`,
  },
  lack_of_fit: {
    ru: `Отклонения средних по уровням x от прямой значимы: прямая не описывает зависимость.`,
    en: `Deviations of the group means at each x from the fitted line are significant: a straight line does not describe the relationship.`,
    pt: `Os desvios das médias em cada x em relação à reta são significativos: a reta não descreve a relação.`,
  },
  lack_of_fit_unavailable: {
    ru: `Проверка неадекватности требует модели со свободным членом, не менее 3 уровней x и повторённых значений x.`,
    en: `The lack-of-fit test needs a model with an intercept, at least 3 levels of x and replicated x values.`,
    pt: `O teste de falta de ajustamento requer um modelo com ordenada na origem, pelo menos 3 níveis de x e valores de x repetidos.`,
  },
  extrapolation: {
    ru: `Вне наблюдённого диапазона x [{low}; {high}]: {values} — форма связи там не проверена (экстраполяция).`,
    en: `Outside the observed range of x [{low}; {high}]: {values} — the form of the relationship there is unchecked (extrapolation).`,
    pt: `Fora do intervalo observado de x [{low}; {high}]: {values} — a forma da relação aí não foi verificada (extrapolação).`,
  },
  calibration_no_values: {
    ru: `Укажите новые значения y через «;».`,
    en: `Enter the new y values separated by “;”.`,
    pt: `Indique os novos valores de y separados por “;”.`,
  },
  fieller_undefined: {
    ru: `Наклон не отличается значимо от нуля (g = {g} ≥ 1): пределы Филлера не существуют.`,
    en: `The slope is not significantly different from zero (g = {g} ≥ 1): Fieller limits do not exist.`,
    pt: `O declive não difere significativamente de zero (g = {g} ≥ 1): os limites de Fieller não existem.`,
  },
  deletion_outliers: {
    ru: `Наблюдений с |удалённым остатком| > 2: {count} (при нормальности ожидается около {expected}), строки {rows}. Проверьте их по первичным записям; удалять без найденной причины нельзя.`,
    en: `Observations with |deletion residual| > 2: {count} (about {expected} expected under normality), rows {rows}. Check them against the original records; do not remove them without a found cause.`,
    pt: `Observações com |resíduo de eliminação| > 2: {count} (cerca de {expected} esperadas sob normalidade), linhas {rows}. Verifique-as nos registos originais; não as remova sem causa identificada.`,
  },
  influential_points: {
    ru: `Влиятельных наблюдений (модифицированная статистика Кука выше порога): {count}, строки {rows}. Сравните подгонку с ними и без них; удалять без найденной ошибки нельзя.`,
    en: `Influential observations (modified Cook's statistic above the threshold): {count}, rows {rows}. Compare the fit with and without them; do not remove them without a found error.`,
    pt: `Observações influentes (estatística de Cook modificada acima do limiar): {count}, linhas {rows}. Compare o ajustamento com e sem elas; não as remova sem um erro identificado.`,
  },
  collinearity: {
    ru: `VIF > 10: {variables}. Изучи коллинеарность и решите, нужны ли все эти переменные; порог — не правило удаления.`,
    en: `VIF > 10: {variables}. Investigate the collinearity and decide whether all these variables are needed; the threshold is not a deletion rule.`,
    pt: `VIF > 10: {variables}. Investigue a colinearidade e decida se todas estas variáveis são necessárias; o limiar não é uma regra de remoção.`,
  },
  aic_scale: {
    ru: `AIC здесь — N·ln RSS + 2p (Welham, Table 14.11); step() и extractAIC в R дают n·ln(RSS/n) + 2p — на {shift} меньше. Разности AIC и выбор модели те же.`,
    en: `AIC here is N·ln RSS + 2p (Welham, Table 14.11); step() and extractAIC in R give n·ln(RSS/n) + 2p, which is {shift} smaller. AIC differences and the chosen model are the same.`,
    pt: `Aqui o AIC é N·ln RSS + 2p (Welham, Table 14.11); step() e extractAIC no R dão n·ln(RSS/n) + 2p, menos {shift}. As diferenças de AIC e o modelo escolhido são os mesmos.`,
  },
  perfect_collinearity: {
    ru: `Переменные линейно зависимы: {groups}. Удалите по одной переменной из каждой группы.`,
    en: `The variables are linearly dependent: {groups}. Remove one variable from each group.`,
    pt: `As variáveis são linearmente dependentes: {groups}. Remova uma variável de cada grupo.`,
  },
  extrapolation_multi: {
    ru: `Точки предсказания вне диапазона данных по: {variables} — это экстраполяция. Учтите и совместный разброс переменных.`,
    en: `Prediction points lie outside the data range for: {variables} — this is extrapolation. Also consider the joint spread of the variables.`,
    pt: `Os pontos de previsão estão fora do intervalo dos dados para: {variables} — isto é extrapolação. Considere também a dispersão conjunta das variáveis.`,
  },
  selection_cycle: {
    ru: `Отбор зациклился на {variables}: переменная исключена — проверьте её маргинальный F-тест.`,
    en: `Selection cycled on {variables}: the variable was excluded — check its marginal F-test.`,
    pt: `A seleção entrou em ciclo em {variables}: a variável foi excluída — verifique o seu teste F marginal.`,
  },
  selection_caution: {
    ru: `Автоматический отбор — первый шаг: сравните моделей-кандидатов, проверьте остатки и биологический смысл.`,
    en: `Automatic selection is a first step: compare candidate models, check residuals and biological meaning.`,
    pt: `A seleção automática é um primeiro passo: compare modelos candidatos, verifique resíduos e o significado biológico.`,
  },
  group_too_small: {
    ru: `В группе {group} меньше {min} наблюдений — сравнение линий между группами ненадёжно.`,
    en: `Group {group} has fewer than {min} observations — comparing lines across groups is unreliable.`,
    pt: `O grupo {group} tem menos de {min} observações — comparar retas entre grupos não é fiável.`,
  },
  groups_poor_overlap: {
    ru: `Диапазоны x групп мало перекрываются ({pairs}): различия сдвигов и наклон могут смешиваться.`,
    en: `The x ranges of the groups overlap little ({pairs}): intercept differences and the slope may be confounded.`,
    pt: `Os intervalos de x dos grupos sobrepõem-se pouco ({pairs}): diferenças de ordenada e o declive podem confundir-se.`,
  },
  blocked_regression_invalid: {
    ru: `Нужно не меньше 2 блоков и 3 уровней x, чтобы проверить неадекватность прямой.`,
    en: `At least 2 blocks and 3 levels of x are needed to test the straight line for lack of fit.`,
    pt: `São necessários pelo menos 2 blocos e 3 níveis de x para testar a falta de ajustamento da reta.`,
  },
  covariate_related: {
    ru: `Ковариата различается между обработками ({terms}): спроси, почему, и интерпретируй скорректированные средние осторожно.`,
    en: `The covariate differs between treatments ({terms}): ask why, and interpret the adjusted means with care.`,
    pt: `A covariável difere entre tratamentos ({terms}): pergunte porquê e interprete as médias ajustadas com cautela.`,
  },
  ancova_few_per_group: {
    ru: `В некоторых группах не больше {n} наблюдений: проверка отдельных линий ненадёжна.`,
    en: `Some groups have at most {n} observations: the separate-lines check is unreliable.`,
    pt: `Alguns grupos têm no máximo {n} observações: a verificação de retas separadas não é fiável.`,
  },
  mixed_too_large: {
    ru: `Слишком много наблюдений для смешанной модели в браузере (больше 2000).`,
    en: `Too many observations for a mixed model in the browser (more than 2000).`,
    pt: `Demasiadas observações para um modelo misto no navegador (mais de 2000).`,
  },
  mixed_no_structure: {
    ru: `Нужен структурный фактор (блок, ферма) минимум с 2 уровнями.`,
    en: `A structural factor (block, farm) with at least 2 levels is required.`,
    pt: `É necessário um fator estrutural (bloco, exploração) com pelo menos 2 níveis.`,
  },
  reml_not_converged: {
    ru: `REML не сошёлся: проверьте структуру — один и тот же член в фиксированной и случайной модели или страта без остаточных df.`,
    en: `REML did not converge: check the structure — the same term in the fixed and random models, or a stratum with no residual df.`,
    pt: `O REML não convergiu: verifique a estrutura — o mesmo termo nos modelos fixo e aleatório, ou um estrato sem graus de liberdade residuais.`,
  },
  negative_variance_component: {
    ru: `Отрицательная компонента дисперсии ({terms}): единицы внутри уровня похожи меньше, чем между уровнями. Оценка сохранена (как в GenStat), структуру из модели не удалять.`,
    en: `Negative variance component ({terms}): units within a level are less alike than between levels. The estimate is kept (as in GenStat); do not drop the structure from the model.`,
    pt: `Componente de variância negativa ({terms}): as unidades dentro de um nível são menos semelhantes do que entre níveis. A estimativa é mantida (como no GenStat); não retire a estrutura do modelo.`,
  },
  nonorthogonal_design: {
    ru: `Факторы неортогональны ({pairs}): суммы квадратов зависят от порядка подгонки — сравните последовательные таблицы и SS типа II.`,
    en: `The factors are non-orthogonal ({pairs}): sums of squares depend on the fitting order — compare the sequential tables and Type II SS.`,
    pt: `Os fatores não são ortogonais ({pairs}): as somas de quadrados dependem da ordem de ajustamento — compare as tabelas sequenciais e as SS de tipo II.`,
  },
  lack_of_fit_no_repeats: {
    ru: `Уровней x {levels} при {n} наблюдениях: x почти не повторяется, чистой ошибки нет — неадекватность не проверялась, остаток модели — общий (гл. 12.8). Для проверки нужно в среднем ≥ 2 наблюдений на уровень x и ≤ {max_levels} уровней.`,
    en: `{levels} x levels for {n} observations: x hardly repeats, there is no pure error — lack of fit was not tested, the model residual is the overall one (ch. 12.8). Testing needs on average ≥ 2 observations per x level and ≤ {max_levels} levels.`,
    pt: `{levels} níveis de x para {n} observações: x quase não se repete, não há erro puro — a falta de ajuste não foi testada, o resíduo do modelo é o global (cap. 12.8). O teste exige em média ≥ 2 observações por nível de x e ≤ {max_levels} níveis.`,
  },
  prediction_identical_cells: {
    ru: `Итоговая модель не содержит части факторов: ячейки, различающиеся только ими, имеют одинаковые предсказания, их пары ({pairs}) не сравниваются.`,
    en: `The final model omits some factors: cells that differ only in them have identical predictions, so their pairs ({pairs}) are not compared.`,
    pt: `O modelo final omite alguns fatores: células que diferem só neles têm previsões idênticas, os seus pares ({pairs}) não são comparados.`,
  },
  prediction_not_estimable: {
    ru: `Часть комбинаций не оценивается итоговой моделью (пустые ячейки при взаимодействии): их предсказания пропущены.`,
    en: `Some combinations cannot be estimated by the final model (empty cells with an interaction): their predictions are omitted.`,
    pt: `Algumas combinações não são estimáveis pelo modelo final (células vazias com interação): as previsões foram omitidas.`,
  },
  healy_westmacott_approximate: {
    ru: `Таблица Хили–Уэстмакотта приближённая: SS вариантов завышены, SE занижены; при многих пропусках она преувеличивает значимость. Точная таблица — основная.`,
    en: `The Healy–Westmacott table is approximate: treatment SS are inflated and SEs too small; with many missing values it overstates significance. The exact table is the main one.`,
    pt: `A tabela de Healy–Westmacott é aproximada: as SS de tratamentos estão inflacionadas e os EP subestimados; com muitos valores em falta exagera a significância. A tabela exata é a principal.`,
  },
  healy_westmacott_unavailable: {
    ru: `Хили–Уэстмакотт доступен только для полной факторной модели без блока и без пустых ячеек.`,
    en: `Healy–Westmacott is available only for a full factorial model without blocks or empty cells.`,
    pt: `Healy–Westmacott só está disponível para um modelo fatorial completo sem blocos nem células vazias.`,
  },
  rcbd_unequal_subsamples: {
    ru: `Число измерений на делянку разное — для такого (несбалансированного) случая нужны смешанные модели.`,
    en: `The number of measurements per plot differs — this unbalanced case needs mixed models.`,
    pt: `O número de medições por parcela difere — este caso não equilibrado requer modelos mistos.`,
  },
  rcbd_incomplete: {
    ru: `Не каждый вариант встречается ровно один раз в каждом блоке: дизайн неполный или несбалансированный.`,
    en: `Not every treatment appears exactly once in every block: the design is incomplete or unbalanced.`,
    pt: `Nem todos os tratamentos aparecem exatamente uma vez em cada bloco: o delineamento está incompleto ou desequilibrado.`,
  },
  rcbd_too_small: {
    ru: `Нужно не меньше 2 блоков и 2 вариантов.`,
    en: `At least 2 blocks and 2 treatments are required.`,
    pt: `São necessários pelo menos 2 blocos e 2 tratamentos.`,
  },
  levene_undefined: {
    ru: `Тест Левене не определён: в группах слишком мало наблюдений. Равенство дисперсий не проверено.`,
    en: `Levene's test is undefined: the groups have too few observations. Equality of variances was not checked.`,
    pt: `O teste de Levene não está definido: os grupos têm poucas observações. A igualdade de variâncias não foi verificada.`,
  },
  transform_domain_log: {
    ru: `Логарифм определён только для положительных значений. Добавьте сдвиг c (предложение по данным: c = {suggested_offset}).`,
    en: `The logarithm is defined only for positive values. Add an offset c (suggested from the data: c = {suggested_offset}).`,
    pt: `O logaritmo só está definido para valores positivos. Adicione um desvio c (sugestão a partir dos dados: c = {suggested_offset}).`,
  },
  transform_domain: {
    ru: `Значения вне области трансформации (√ — неотрицательные; logit — строго между 0 и 1 или 0 и 100). Проверьте данные или задайте сдвиг c.`,
    en: `Values are outside the transformation's domain (√ needs non-negative values; logit needs values strictly between 0 and 1 or 0 and 100). Check the data or set an offset c.`,
    pt: `Valores fora do domínio da transformação (√ exige valores não negativos; logit exige valores estritamente entre 0 e 1 ou 0 e 100). Verifique os dados ou defina um desvio c.`,
  },
  back_transform_out_of_range: {
    ru: `После обратного преобразования границы интервала вышли за допустимую шкалу (например, отрицательные счёты). Для таких данных лучше обобщённая линейная модель (GLM).`,
    en: `After back-transformation the interval limits fall outside the valid scale (e.g. negative counts). A generalized linear model (GLM) is better suited to such data.`,
    pt: `Após a retransformação, os limites do intervalo saem da escala válida (por exemplo, contagens negativas). Um modelo linear generalizado (GLM) é mais adequado a estes dados.`,
  },
  zero_group_variance: {
    ru: `В одной из групп все значения одинаковы — тест Бартлетта неприменим.`,
    en: `All values in one of the groups are identical — Bartlett's test cannot be applied.`,
    pt: `Todos os valores de um dos grupos são iguais — o teste de Bartlett não se aplica.`,
  },
  bartlett_unequal_variances: {
    ru: `Дисперсии групп различаются (тест Бартлетта). Если дисперсия растёт вместе со средним — попробуйте трансформацию отклика; тест чувствителен и к ненормальности.`,
    en: `Group variances differ (Bartlett's test). If the variance grows with the mean, try transforming the response; the test is also sensitive to non-normality.`,
    pt: `As variâncias dos grupos diferem (teste de Bartlett). Se a variância cresce com a média, experimente transformar a resposta; o teste também é sensível à não normalidade.`,
  },
  potential_outliers: {
    ru: `Наблюдений с |стандартизованным остатком| > 2: {count} (при нормальности ожидается около {expected}). Проверьте их по первичным записям; удалять без найденной причины нельзя.`,
    en: `Observations with |standardized residual| > 2: {count} (about {expected} expected under normality). Check them against the original records; do not remove them without a found cause.`,
    pt: `Observações com |resíduo estandardizado| > 2: {count} (cerca de {expected} esperadas sob normalidade). Verifique-as nos registos originais; não as remova sem causa identificada.`,
  },
  permutation_unequal_variances: {
    ru: `Дисперсии групп неоднородны; перестановочный тест предполагает однородные дисперсии.`,
    en: `Group variances are heterogeneous; the permutation test assumes homogeneous variances.`,
    pt: `As variâncias dos grupos são heterogéneas; o teste de permutação pressupõe variâncias homogéneas.`,
  },
  no_residual_variation: {
    ru: `Остаточной вариации нет (внутри групп значения одинаковы или модель описывает данные точно): стандартные ошибки равны нулю, F, t и доверительные интервалы не определены.`,
    en: `There is no residual variation (values within groups are identical, or the model fits the data exactly): standard errors are zero, and F, t and confidence intervals are undefined.`,
    pt: `Não há variação residual (os valores dentro dos grupos são iguais ou o modelo ajusta os dados exatamente): os erros padrão são nulos e F, t e os intervalos de confiança ficam indefinidos.`,
  },
  sk_unbalanced: {
    ru: `Повторность неравная: Скотт–Нотт взят с гармоническим средним r = {r} — приближение классической процедуры.`,
    en: `Replication is unequal: Scott–Knott uses the harmonic mean r = {r} — an approximation of the classical procedure.`,
    pt: `A repetição é desigual: o Scott–Knott usa a média harmónica r = {r} — uma aproximação do procedimento clássico.`,
  },
  unadjusted_comparisons: {
    ru: `Попарные p и интервалы разностей без поправки на множественность. Для всех попарных сравнений используйте Tukey HSD.`,
    en: `Pairwise p-values and difference intervals are not adjusted for multiplicity. For all pairwise comparisons use Tukey HSD.`,
    pt: `Os valores p e intervalos das diferenças não estão ajustados para multiplicidade. Para todas as comparações par a par use Tukey HSD.`,
  },
  no_variation_corr: {
    ru: `Одна из переменных не варьирует — корреляция не определена.`,
    en: `One of the variables does not vary — the correlation is undefined.`,
    pt: `Uma das variáveis não varia — a correlação é indefinida.`,
  },
  perfect_correlation: {
    ru: `Точки лежат точно на одной прямой (|r| = 1): t-статистика не определена.`,
    en: `The points lie exactly on a straight line (|r| = 1): the t-statistic is undefined.`,
    pt: `Os pontos estão exatamente numa reta (|r| = 1): a estatística t é indefinida.`,
  },
  correlation_linear_only: {
    ru: `r измеряет только линейную связь: r ≈ 0 не исключает нелинейной зависимости, а корреляция не означает причинности. Смотрите диаграмму рассеяния.`,
    en: `r measures only linear association: r ≈ 0 does not rule out a nonlinear relationship, and correlation does not imply causation. Check the scatter plot.`,
    pt: `r mede apenas associação linear: r ≈ 0 não exclui uma relação não linear, e correlação não implica causalidade. Veja o diagrama de dispersão.`,
  },
  file_empty: {
    ru: `Файл пустой — в нём нет данных для анализа.`,
    en: `The file is empty — there is no data to analyze.`,
    pt: `O ficheiro está vazio — não há dados para analisar.`,
  },
  no_data_rows: {
    ru: `В файле есть заголовок, но нет строк с данными. Проверьте, что файл содержит записи под названиями колонок.`,
    en: `The file has a header but no data rows. Check that it contains records under the column names.`,
    pt: `O ficheiro tem cabeçalho mas nenhuma linha de dados. Verifique se contém registos sob os nomes das colunas.`,
  },
  no_columns: {
    ru: `Не удалось распознать колонки. Возможно, это не таблица CSV — проверьте формат файла.`,
    en: `Could not detect columns. This may not be a CSV table — check the file format.`,
    pt: `Não foi possível detetar colunas. Pode não ser uma tabela CSV — verifique o formato do ficheiro.`,
  },
  no_numeric: {
    ru: `В таблице нет данных для анализа. Нужна хотя бы одна колонка с числами или две колонки категорий (например, сорт и степень поражения — для таблицы сопряжённости). Если числа распознались как текст — измените тип колонки в разделе «Детали по колонкам».`,
    en: `The table has nothing to analyze. It needs at least one column of numbers or two columns of categories (for example, variety and disease score, for a contingency table). If numbers were read as text, change the column type under "Column details".`,
    pt: `A tabela não tem dados para análise. É preciso pelo menos uma coluna de números ou duas colunas de categorias (por exemplo, variedade e grau de infeção, para uma tabela de contingência). Se os números foram lidos como texto, altere o tipo da coluna em "Detalhes das colunas".`,
  },
  comma_ambiguous: {
    ru: `Запятая в числах прочитана как десятичная: {example} = {read}. Если это разделитель тысяч, уберите её из файла.`,
    en: `The comma in numbers was read as a decimal mark: {example} = {read}. If it separates thousands, remove it from the file.`,
    pt: `A vírgula nos números foi lida como separador decimal: {example} = {read}. Se separar milhares, remova-a do ficheiro.`,
  },
  batch_mixed_rows: {
    ru: `Раскладка «блок × группа» неполная или в ячейке несколько строк. Для этих откликов взята смешанная модель с теми же блоками: {responses}.`,
    en: `The block × group layout is incomplete or has several rows per cell. These responses use a mixed model with the same blocks: {responses}.`,
    pt: `A disposição bloco × grupo está incompleta ou tem várias linhas por célula. Estas respostas usam um modelo misto com os mesmos blocos: {responses}.`,
  },
  one_column_comma: {
    ru: `Файл прочитан как одна колонка «{name}», запятая в числах — десятичная: {example} = {read}. Если колонок две, разделите их точкой с запятой или табуляцией.`,
    en: `The file was read as one column "{name}", with a decimal comma: {example} = {read}. If there are two columns, separate them with a semicolon or a tab.`,
    pt: `O ficheiro foi lido como uma só coluna "{name}", com vírgula decimal: {example} = {read}. Se houver duas colunas, separe-as com ponto e vírgula ou tabulação.`,
  },
  low_encoding_confidence: {
    ru: `Кодировка определена с низкой уверенностью — проверьте предпросмотр.`,
    en: `Encoding detected with low confidence — check the preview.`,
    pt: `Codificação detetada com baixa confiança — verifique a pré-visualização.`,
  },
  unknown_encoding_utf8: {
    ru: `Неизвестная кодировка, использована UTF-8.`,
    en: `Unknown encoding, UTF-8 was used.`,
    pt: `Codificação desconhecida, foi usado UTF-8.`,
  },
  unreadable_chars: {
    ru: `В тексте есть нечитаемые символы — вероятно, кодировка неверна.`,
    en: `The text has unreadable characters — the encoding is probably wrong.`,
    pt: `O texto tem caracteres ilegíveis — a codificação está provavelmente errada.`,
  },
  unstable_delimiter: {
    ru: `Разделитель нестабилен по строкам — проверьте предпросмотр.`,
    en: `The delimiter is inconsistent across rows — check the preview.`,
    pt: `O separador é inconsistente entre linhas — verifique a pré-visualização.`,
  },
  duplicate_rows: {
    ru: `Полностью совпадающие строки ({n} повторов): {rows}. Проверьте, не введены ли они дважды; удалять — только по первичным записям.`,
    en: `Fully identical rows ({n} repeats): {rows}. Check whether they were entered twice; delete only on the evidence of the original records.`,
    pt: `Linhas totalmente idênticas ({n} repetições): {rows}. Verifique se foram introduzidas duas vezes; elimine apenas com base nos registos originais.`,
  },
  too_many_rows: {
    ru: `Строк {n_rows} — для браузера это много. Профилирование сделано по первым {limit}.`,
    en: `{n_rows} rows — that's a lot for the browser. Profiling used the first {limit}.`,
    pt: `{n_rows} linhas — é muito para o navegador. A análise usou as primeiras {limit}.`,
  },
};

/** Подставить {name} из params в шаблон. */
function fill(template: string, params: Record<string, unknown>): string {
  return template.replace(/\{(\w+)\}/g, (_, key) =>
    key in params ? String(params[key]) : `{${key}}`,
  );
}

/** Шаблон сообщения с плейсхолдерами {name}; undefined — код неизвестен. */
export const messageTemplate = (code: string, lang: Lang): string | undefined => TEMPLATES[code]?.[lang];

/** Перевести одно сообщение ядра на указанный язык. */
export function translateMessage(msg: CoreMessage, lang: Lang): string {
  const template = TEMPLATES[msg.code]?.[lang];
  if (!template) return msg.message; // неизвестный код — русский фолбэк
  const params = { ...(msg.params ?? {}) };
  // «why» — код причины внутри другого сообщения: её параметры лежат рядом.
  if ("why" in params) params.reason = params.why ? translateMessage({ ...msg, code: String(params.why), message: "", params: { ...params, why: "" } }, lang) : "";
  return fill(template, params).trim();
}

/** Хук: функция перевода сообщений ядра на текущем языке. */
export function useCoreMessage(): (msg: CoreMessage) => string {
  const lang = useLang();
  return (msg: CoreMessage) => translateMessage(msg, lang);
}
