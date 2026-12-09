# p-адический ИИ: слова и предложения как векторы на линии Берковича

Самодостаточная рабочая сборка. Всё, что нужно для запуска — в этой папке (`src/`, `scripts/`,
`tests/`, `models/`, `requirements.txt`). Данные скачиваются скриптами (см. §5).

Проект прошёл два больших этапа:
1. **Геометрия слов** — слово → место (узел/категория) на **p-адическом дереве понятий**,
   вложенном в **линию Берковича** (§1–§3, результаты §7).
2. **Алгебра слов и предложений** — слово/предложение как **вектор** в `Z_q^D` с точной
   обратимой алгеброй, признаками из онтологии и (в плане) фрактальным глобальным вектором `G`
   (§3, подразделы «Вектор…»; спецификация — `docs/SPEC_VECTORS.md`).

---

## 1. Задачи

**Главная цель.** ИИ, который можно **обучать и применять параллельно на разных машинах**, а
также **обучать индуктивно** (новые слова), при этом его внутренний аппарат — **p-адика,
линия Берковича, рекурсивность и фрактальность**.

**Текущая задача.** Классификация слов: слово → место (узел/категория) на **p-адическом дереве
понятий**, вложенном в **линию Берковича**. Дерево берётся из онтологии (WordNet / RuWordNet),
но может **расти** при обучении.

**Подзадачи (1–10 — геометрия слов; 11–15 — векторный слой, реализованы):**
1. Онтология как цель обучения (дистанция дерева) + непрерывный уровень (континуум Берковича).
2. Преодолеть конкурента **Poincaré** (гиперболические эмбеддинги).
3. Точное **слияние/деление** обученных поддеревьев (параллелизм на разных машинах).
4. Локальная структура: **prefix/routing-CE**.
5. Согласование **базы q**; анализ **DAG/полисемии**.
6. Замороженный протокол оценки **K3-v2** (EN + RU + масштаб).
7. **Рост дерева** по остатку + MDL и **Γ_p**-релаксация (тип-2 узлы).
8. **Runnable-слой**: save/load, classify/place, CLI; транспорт поддеревьев между машинами.
9. **Индуктивный** энкодер (word→адрес), семантические признаки из глосс.
10. **WSD** (снятие полисемии, Lesk) — *baseline*, доступен как опция API (`context`/`wsd`);
    качество не измерено (нет корпуса). **EN↔RU co-location** через OMW/RU-OMW.
11. **Векторная алгебра** слов: `|человек| + |мужской_пол| = |мужчина|` — точные обратимые `±`
    на `Z_q^D` (`fractal_vector`).
12. **Признаки из DAG + глоссов**: `|понятие| = Σ |признак|`; конъюнкция сохраняется
    (без редукции `single_parent`) — `fractal_features`.
13. **Фразовый вектор** (роли = блоки): `|объект| + |действие| + |субъект| = |результат|`, да/нет;
    перестановка ролей различима, порядок слов — нет (`phrase_vector`).
14. **Глобальный вектор `G`**: безпотерянная фрактальная грамматика с указателями
    (`value(decode(encode(f))) == value(f)`, MDL «указатель vs инлайн»; `global_vector`).
15. **Мульти-POS типовое дерево** (entity/action/property/manner): единая онтология всех
    частей речи с типовым корнем — `multipos` (EN WordNet + RU RuWordNet).

---

## 2. Дизайн (архитектура)

Объект — **два согласованных представления**: (а) **геометрия** — дерево-классификатор на линии
Берковича (слово → место); (б) **алгебра** — слово/предложение как вектор `Z_q^D` с точными
операциями (подразделы «Вектор…» в §3):

```
онтология (WordNet/RuWordNet)
        │  is-a рёбра, леммы, глоссы, ili
        ▼
   PadicTree  ── адрес узла = путь от корня (мл. разряд = выбор у корня)
        │        d_p(u,v) = q^(-depth(LCA(u,v)))   ← метрика ЧТЕНИЯ
        ▼
BerkovichEncoder ── θ (адрес, ℝ^D) + ℓ (уровень/радиус, ℝ)
        │             d_B = ℓu+ℓv−2·min(ℓu,ℓv,firstdiff)  ← метрика ОПТИМИЗАЦИИ
        │             лосс: фит к дистанции онтологии + routing-CE + tie
        ▼
BerkovichModel ── save/load (sha256) · classify(word) · place(word) · gamma_relax
        │
        ├─ split_into_models / merge  → параллельное обучение на разных машинах
        ├─ InductiveEncoder (n-граммы+глосса) → позиция НОВЫХ слов
        └─ padic_growth: grow_tree (остаток+MDL) — дерево растёт из данных
```

**Векторный слой (алгебра, `docs/SPEC_VECTORS.md`).** Параллельно геометрии — представление
слов/предложений как векторов:

```
онтология (DAG; леммы + глоссы)
        ▼
Features ──────── |понятие| = Σ |признак|            (fractal_features)
        ▼
FractalVector ∈ Z_q^D ── точные ± (mod q), снап R^D→Z_q^D, d_p = q^(−v_q(Δ))   (fractal_vector)
        ▼
PhraseLayout ──── роли = блоки: |объект|+|действие|+|субъект|, да/нет, метрика max  (phrase_vector)
        ▼
G (указатели) ─── безпотерянная фрактальная грамматика форм, расширяемая (global_vector)
```

Ключевые связи:
- **глубина узла = −log_q(радиус)** точки Берковича (уровень абстракции);
- усечение младших разрядов = подъём по Берковичу = предок (грубое понятие);
- **фрактальность**: слияние под новый корень делит все `d_B` ровно на `q` (I11);
- **точная декомпозиция**: дизъюнктные подшары независимы ⇒ параллелизм (I12/I13).

---

## 3. Математический аппарат

**p-адика.** `v_p`, нормa `|·|_p` (неархимедова), ультраметрика (сильное неравенство
треугольника): `d(x,z) ≤ max(d(x,y), d(y,z))`. База `q` должна быть **простой** и
**≥ ветвления** (иначе «алиасинг» цифр в адресе: `round(θ) mod q` не различит сиблингов).
Простота нужна для поля вычетов `F_q` и **мультипликативности** `v_q`; составная база
(историческое `4 = 2²`) её ломает: `v_4(2)+v_4(2)=0 ≠ v_4(4)=1`. По умолчанию
`q = choose_base(max_arity)` — наименьшее простое ≥ ветвления (для подграфа `animal` это 47).
См. `src/padic_base.py`.

**Линия Берковича** `A^{1,an}` над `Q_p` — метрическое R-дерево:
- **тип I** (ℓ=∞, r=0) — рациональные точки; **тип II** (ℓ ∈ ℤ, r ∈ q^ℤ) — точки ветвления
  (узлы); **тип III** (ℓ ∉ ℤ) — внутренности рёбер (непрерывное «скольжение»).
- **Путевая метрика**: `d_B(p₁,p₂) = (ℓ₁−j)+(ℓ₂−j)`, `j = min(ℓ₁, ℓ₂, firstdiff)`,
  где `firstdiff` — индекс первого несовпадающего разряда адресов.
- Для узлов: `d_B` = граф-расстояние дерева; `q^(−j)` = ультраметрика чтения `d_p`.
  Обратная связь: `j = (ℓ₁+ℓ₂−d_B)/2`, т.е. метрика обучения `d_B` восстанавливает метрику
  чтения `d_p` (согласованность закреплена тестом `test_reading_metric_matches_optimization_metric`).
  В отчётах-абляциях печатаются **обе** метрики: `MRR`/`rho` по `d_B` и `MRRp`/`rho_p` по `d_p`
  (`BerkovichEncoder.dp_fn`); замороженный критерий K3-v2 по-прежнему считается по `d_B`.

**Γ_p-релаксация (канонизация).** `r = q^(−ℓ)`; точка **типа II** ⟺ `ℓ ∈ ℤ`. Обучение идёт
в континууме (вещественные `ℓ` — точки **типа III**, именно они дают гладкий градиент), затем
узлы «садятся» на скелет `Γ_p` округлением `ℓ` к целому. `q` в снапе не участвует: `r ∈ q^ℤ ⟺ ℓ ∈ ℤ`.
`BerkovichModel.gamma_relax()` возвращает статистику — доли нецелых `ℓ` до/после и **цену**
(изменение fit `mean((d_B−T)²)` к граф-дистанции), т.к. релаксация меняет `d_B`.

**Рост дерева (G4).** Жадное разбиение листьев на `q` детей с приёмом по стоимости
`Σ_{i<j}(d_p(i,j) − D*_ij)² + λ·n_nodes` (остаток + **MDL**). Цель `D*` — ультраметрика данных
(реальной онтологии). Разбиение — по ведущей координате MDS + q-средние (квантильный старт).

**Оптимизация.** `θ`(адрес) и `ℓ`(уровень) обучаются Adam'ом; градиент через «мягкую» `d_B`
(аналитический; `k_soft` = ожидаемый первый разряд, smooth-min). Плюс `STE` (тип-1) в
`padic_opt` для дискретных p-адических параметров.

**Лоссы.** `L = fit_weight·mean((d_B−T)²) + route_weight·route_CE (+ tie)`:
- `T` — граф-дистанция онтологии (онтология как цель);
- `route_CE` — иерархический softmax по ветвлениям (prefix-CE);
- `tie` — притягивание эквивалентных концептов (EN↔RU).

**Индукция.** `word → (θ, ℓ)` через MLP над признаками `[символьные n-граммы | bag-of-words
глоссы]` (дистилляция позиций лемм). Семантика — из глосс; орфография — из n-грамм.

**DAG → дерево (редукция `single_parent`).** Выбирается **один** родитель: **первый по алфавиту
родитель, не замыкающий цикл** (детерминированное соглашение; остальные гиперонимы отбрасываются).
Цена редукции печатается DAG-скриптом: `multi_parent_nodes`, `dropped-by-single_parent`.

**MERU (baseline DAG).** Конусные эмбеддинги в шаре Пуанкаре: `score(i,j)=cos(угол)−cos(α_i)`,
`i` — предок `j` при `score ≥ 0` (обрабатывает частичный порядок / DAG напрямую).

**Многоязычность.** OMW даёт леммы языков для EN-синсетов; привязка лемм к узлам EN-дерева ⇒
слово любого языка указывает на тот же узел (EN↔RU co-location через RU-OMW).

**Векторный носитель (`Z_q^D`, carry-free).** Слово/предложение — элемент `Z_q^D` (`q` простое):
сложение/вычитание **покоординатные `mod q`** (абелева группа `(Z/q)^D`) ⇒ **точные и обратимы**
(`(a+b)−b=a`, `a+(−a)=0`); переноса между разрядами нет (в отличие от кольца `Z_q`). Метрика
чтения — ультраметрика первого различающегося разряда `d_p(x,y)=q^(−v_q(x−y))` (та же, что у
дерева). Обучение — в `R^D`, затем канонизация `snap: R^D→Z_q^D` (аналог Γ_p). `src/fractal_vector.py`.

**Признаки (`|понятие| = Σ |признак|`).** Признаки берутся из **глоссов и лемм** (общий признак ⇒
общий генератор) и наследуются **транзитивно по всем гиперонимам DAG**; поэтому конъюнкция
сохраняется (у `man` два гиперонима — `male person` и `adult`, — а редукция `single_parent` один
из них отбрасывает). Инвариант: `|person| + |male| = |male person|`, `|male person| + |child| = |boy|`.
`src/fractal_features.py`.

**Фразовый вектор (роли = блоки).** `|объект| + |действие| + |субъект| = |результат|`: каждая роль
занимает свой блок (прямая сумма), поэтому **перестановка ролей различима** (а мешок слов — нет:
`see+cat+dog` коммутативен), а **порядок слов не важен** (актив/пассив дают один вектор). Метрика —
`max` по блокам `d_p`. `src/phrase_vector.py`. Роли можно выводить из **частей речи**
(`role_parser.assign_roles(tokens, wv)`: SVO — действие = предикат, сущности до/после =
агент/пациент; `VectorModel.sentence_from_tokens(...)`). **Модификаторы** (`property`) крепятся к
сущности-голове по порядку слов (`adj_pos`: EN — к следующей, RU — к предыдущей): «big dog» →
`agent = [big, dog]`; «dog see big cat» → `patient = [big, cat]` (блок = сумма векторов).
**Доп. роли** `recipient`/`instrument`/`location` — по предлогу-маркеру (`cues`, EN/RU):
«dog see cat **to** bird» → `recipient = bird`; «… **with** bird» → `instrument = bird`.
**Роли как DAG** (`src/role_dag.py`, MERU-идея «конусов»): `PhraseLayout.valency_distance` —
широкая роль покрывает узкую (`arg ⊃ agent`), сиблинги несравнимы.

**Взаимовычислимость (дифференции Δ).** Связанные слова взаимовычислимы через дифференции:
`|ребёнок| = |родитель| + Σ |признак|` и обратно `|родитель| = |ребёнок| − Σ` (точно в `Z_q^D`).
Диагностика — `src/diff_basis.py` (`reversibility_report`: доля разложимых рёбер, `own(v) = F(v)\F(parent)`).
Числа на реальном EN-подграфе (1631 ребро): `exact_frac = 1.00`, но `inherit_mean = 0.871` и
**базис Δ огромный (`≈7184`)** — разложение обратимо, но **не минимально** (нет MDL). **D2 (сжатие
базиса, `cluster_diffs`)**: слияние дифференций с одинаковым профилем рёбер даёт
`delta 7184 → 3448` (**×0.48**) — оборотная экономия в 2× без потери разложимости. Дальше —
обучение/снап генераторов и внутре-языковая верификация (D3).

**D3 (верификация внутри языка, EN и RU идентично).** `verify_languages`:
| язык | рёбра | `exact_frac` | `delta_orig→merged` | `inherit_mean` |
|---|---|---|---|---|
| EN | 818 | **1.00** | 4291 → 4291 | 0.861 |
| RU | 951 | **1.00** | 4199 → 4199 | 0.800 |

**Взаимовычислимость внутри языка держится строго (100%)** для обоих языков одинаково.
Сжатие «строго по профилю рёбер» на прореженном наборе не экономит (`compress = 1.0`) —
нужен D2b (обучение/слияние генераторов по корреляции), затем согласование Δ EN↔RU (D4).

**D4 (согласование Δ EN↔RU по ILI).** `src/cross_align.py`: прямой «мост по лемме»
(`align_diffs`) на реальных данных даёт `shared = 0` — поверхностные леммы EN (`male`) и RU
(`мужской`) **не совпадают**, т.к. языки разные. ⇒ нужен **настоящий ILI-провайдер** (пары
offset OMW `omw-1.4.zip` + RU-OMW `omw-ru.tab`), который связывает дифференции по смыслу, а не
по строке. Это следующий под-шаг (D4b), опирается на `src/omw.py`.

**D4b (ILI-провайдер).** `ru_offset_map` из `omw-ru.tab` даёт **18241 лемма RU → EN-offset**;
`align_by_ili` связывает RU-дифференции с EN-узлами по общему offset. Реально: **579/2897 (20%)**
RU-дифференций привязываются к EN **по смыслу** («заряд»→`charge`, «свойство»→`attribute`), а не по
строке. ⇒ мост для перевода готов; покрытие ~20% (гранулярность WordNet↔Wikt-OMW).
Условие действует **внутри языка** (EN, RU — идентично) и **между языками** (`кот = cat + male`,
`кошка = cat + female`). Следствие этапа: сначала пересчитать/переобучить языковые сети до
взаимовычислимости внутри, затем связать EN↔RU, затем **слиянием** собрать `unilan` (языковые
модели остаются всегда — для перевода).

**D5 (якоря EN↔RU + обратимая композиция, `src/cross_align.py`).** Якорь = **общий ILI-offset**
(EN-узел и RU-узел одного смысла): EN-offset берётся из id синсета (`n:00001740`), RU — по лемме
через `omw-ru.tab`. Дифференции обеих сторон отображаются в **общий базис генераторов**
(`ili:<offset>` для слов с ILI-offset, `<lang>:<слово>` — языколокальные); тогда перенос языка —
**одна точная обратимая операция** `v_en = v_ru − Δ_ru_en + Δ_en_ru` в `Z_q^D`
(`compose_en_from_ru`; алгебра точна **всегда** — `frac_exact = 1.00`). Прогон
`scripts\run_diff_report.py` (WordNet EN + RuWordNet RU, `--limit 1200`, seed 0): **49 якорей**;
покрытие дифференций мостом `cov_en = 0.62`, `cov_ru = 0.18`; **безпотерянных якорей**
(оба языка добавляют одну и ту же дифференцию, `gens_en == gens_ru`) **0.45**. Общий смысл виден
как общий генератор: offset `00015388` (`animal`/`животное`) присутствует как `ili:00015388` в
**обоих** языках (а языколокальные `en:*`/`ru:*` создают расхождение — оно и захватывается в `Δ`).
Ограничение — покрытие ILI-моста (гранулярность RuWordNet↔Wikt), а не алгебра: вне якорей связь
EN↔RU не определена. Апробация D1–D5 (разложение, сжатие, якоря, композиция) — в одном прогоне
`scripts\run_diff_report.py` → `results/vector/diff_report.txt`.

**D2b (сжатие базиса в генераторы, `compress_basis`).** Дифференции с **согласованными профилями
рёбер** (Jaccard ≥ порога) стягиваются в один генератор; проекция понятия `π(F) = {генератор(w)}`.
В спроектированном `Z_q^{D'}` алгебра остаётся **точной** (линейность: `π(v_child) = π(v_parent)+π(Δ)`),
а измеряемая потеря — только **совпадение разных понятий**. Прогон (WordNet EN + RuWordNet RU,
`--limit 1200`): при пороге **0.5** базис EN **5979 → 4513** (`compress = 0.755`) при
`distinct_frac = 0.994` и `edge_distinct_frac = 0.991`; RU **5989 → 5066** (`0.846`) при `0.994/0.992`.
Агрессивнее (порог 0.3): EN `0.662` (различимость `0.984`), RU `0.796` (`0.971`). Потолок сжатия
задан **одиночными дифференциями** (`frac_df1 ≈ 0.77` — признак встречается ровно на одном ребре, по
корреляции несжимаем). Итог: базис сжимается **≈ на четверть почти без потери разрешающей
способности**; остаток требует не корреляции, а генеративного/MDL-механизма. Кривая «сжатие ↔
различимость» печатается в `diff_report.txt` (`D2b_*`).

**Адресация форм (синонимы/омонимы, `src/addressing.py`).** Надстройка над «слова→векторы»
(**opt-in**, `AddressedVectors`): **синонимы** (леммы одного синсета) получают **под-адрес формы** —
отдельный МЛАДШИЙ разряд `form:<лемма>`; адрес значения (старшие разряды) общий, поэтому синонимы
остаются **близкими, но различимыми** (было — слиты, `v_q = dim`); **омоним** нумеруется: чтения
`слово#1`, `слово#2`, … получают адрес своего смысла. Пример (WordNet, `dog`/`domestic dog`/
`canis familiaris` и 10 смыслов `bank`): у синонимов различие переезжает в младшие разряды
(`v_q = 250/241` из 271), у разных смыслов — в старшие (`bank#1` vs `bank#2`: `v_q = 2`).
Функции: `form_subaddress`, `subaddress_digits` (числовой под-адрес), `readings`/`vector("слово#k")`.
В **геометрии** то же даёт `GeometricAddressing` (над `PadicTree`): под-адрес формы приписывается к
адресу узла синсета (`address_of`) — `dog`/`domestic dog`/`canis familiaris` получают адреса
`…[1,0,0]`/`…[1,0,1]`/`…[1,0,2]` (общий префикс значения, разные младшие разряды, `d_p = q⁻²`);
`readings("bank")` → нумерованные `bank#1…bank#10` с адресами своих узлов (`dp = 1.0`).

**Слои: `unilan` (концепты) → `en`/`ru` (переводчики) → `G`.** `src/unilan.py` собирает **чисто
понятийный слой**: КОНЦЕПТ = общий ILI-ключ `ili:<pos>:<offset>` (POS в ключе — иначе offset'ы
noun/verb/adj склеятся), его вектор — ОБЩИЕ генераторы узлов EN и RU (без поверхностных слов);
языковые **переводчики** дают `{слово→[концепт]}` и `{концепт→{en:[слово],ru:[слово]}}`; **`G`**
(`UniLan.memory`) строится **над концептами** (языкнонезависимо): перевод фразы = замена концептов на
словоформы. Мост — по **всем** частям речи (`omw-ru.tab`: n/v/a/r). Прогон `scripts\run_unilan.py
--limit 1200`: **2953 концепта**, **65 двуязычных**, 7652 генератора; доля переводимых слов
`frac_ru_translatable = 0.043` (EN — 0.042). Слой и переводчики работают, но **покрытие перевода
мало** (мост ILI частичен: `cov_ru = 0.28`; согласуется с D4b/D5). Дальнейший рост (глобальный `G`,
фразы) опирается на эти концепты.

**Полный прогон** (`scripts\run_unilan.py --full` — ВСЕ WordNet/RuWordNet, без лимита): **117659
концептов** (все синсеты EN; RU проецируются на них), **10363 двуязычных**; `n_ili_generators = 61581`;
доля переводимых слов `frac_ru_translatable = 0.448`, `frac_en_translatable = 0.133` — много выше, чем
на подвыборке (`0.043`): узким местом был **размер выборки**, а не метод. Полные языковые модели
(геометрия, без лимита): `scripts\build_full_models.py --lang en|ru` (EN **117664** узла, RU **49717**).
Для сборки на полных данных `fractal_features` ускорен (нижний регистр лексикона один раз; базис без O(N²)).

**Подготовка к обучению в ВОРКЕРАХ** (`scripts\prepare_workers.py --lang en|ru --k N`). Полное дерево
целиком (θ=ℓ=0) не обучается, но `train_part` учит часть на **ограниченной** выборке пар (`sample` +
рёбра), поэтому модель «нарезается» на части + манифест (`hierarchical_split`) и учится воркерами, затем
`merge`. На полных моделях: EN `k=20` → части **1…36060** узлов (median 700); RU `k=20` → **113…16608**
(median 114). **Ограничение:** `parallel.py` не режет **цепочки** (однодетные пути, `max_parts=1`),
поэтому в полном multipos-дереве остаются крупные неразделяемые части (EN 36060/31240/18157): их обучение
тяжело (RAM ~2 ГБ, минуты/эпоху), тогда как обычная часть 319 узлов учится за **~3 с**. Итог: полные модели
**подготовлены** к воркерам, малые/средние части учатся быстро; для равномерности нужно избегать длинных
цепочек. `parallel.py` входит в `code_version`, поэтому правила нарезки менять нельзя.

**Нарезка ПО частям речи** (`scripts\prepare_workers_pos.py --lang en|ru --k N`) режет каждое типовое
поддерево ОТДЕЛЬНО (`__type_entity/action/property/manner__`): **action/property/manner** получаются
**ровно** (EN: action 5×2754, property 6×3027; RU: action 3×2135, property 5×2580), а перекос остаётся
только в **entity** (крупнейшая POS — там и живёт неразделяемая цепочка: EN 36060, RU 16608).
Каталоги частей: `work_<lang>_<type>/` (+ манифест). Это самый ровный из доступных разрезов.

**Многократный перевод туда-сюда — сходится, без бесконтрольного дрейфа.** `UniLan.roundtrip`
= **объединение** переводов (монотонно, не убывает) ⇒ множество растёт до **кластера синонимов/полисемии**
концепта и останавливается. На реальной модели (284 слова): сходятся **за ≤2 раунда** (все),
исходное слово **сохраняется** (потерь нет), но фикс-точка — весь кластер (**медиана 6** слов, макс 19:
`бежать → {бежать,бегать,добежать,побежать,пробегать,…}`). То есть «дрейф» = **расширение (recall) при
падении точности** (возвращается набор синонимов, а не одно слово), а не уход; при однозначной политике
(один канонический смысл на концепт) round-trip идемпотентен.

**Глобальный вектор `G`.** Безпотерянная фрактальная грамматика с указателями (`src/global_vector.py`):
`G` — растущий словарь форм; форма рекурсивна (`s`-слот / `p`-фраза / `R`-указатель); `encode`
сжимает форму в программу указателей, `record` пополняет словарь, `decode` разворачивает,
`value` вычисляет вектор. Инвариант `value(decode(encode(f))) == value(f)` **точный**. MDL
(порог `min_ref_size`) решает «указатель vs инлайн»; числовая суперпозиция (`+`) — только режим
поиска. Фрактальность/неограниченность наследуют I11 (перемасштаб `q`) и рост словаря.
**Чтение** (ассоциативный поиск) — `src/fractal_memory.py`: `recall` по ролям запроса (векторизовано;
ранжирование по `v_q`, а не по float `q^(-v_q)`) vs `recall_superposition` (мешок слов — коллизия).
Спецификация — `docs/SPEC_VECTORS.md`. Память поддерживает **точное `split`/`merge`**
(параллелизм, I12/I13): части независимы (свои `G`), а `recall(..., group=g)` == поиск в части.
`GlobalVector` и `FractalMemory` **сохраняются/загружаются** (`save`/`load`, JSON, sha256-пин) —
память переносима между сессиями/машинами.

**Типовой корень (мульти-POS, `src/multipos.py`).** Единая онтология всех частей речи:
`__root__ → {entity, action, property, manner} → синсеты POS`. Тип — **грубейшее различение**
(первый разряд); `type_features` даёт признак `type:*`. EN-ids пространствуются по POS
(`n:00001740` ≠ `v:00001740`); DAG→лес редукцией `single_parent` (у прилагательных `&` даёт
циклы). Доступно (из `data/`): EN — entity 82115 / action 13767 / property 18156 / manner 3621;
RU — N 29296 / V 7521 / A 12896.

**Слова → векторы** (`src/word_vectors.py`): лемма → синсет(ы) → признаки+тип → `FractalVector`
(полисемия — суперпозиция смыслов); `PhraseLayout`/`FractalMemory` работают с естественными словами.
`attach_multilingual` (OMW/RU-OMW) — алиасы языков как **co-location**: «собака» = «dog» (тот же узел).
**Тип — грубый фильтр полисемии**: `vector(word, type=...)` оставляет только смыслы нужного типа;
`types(word)` / `senses_of_type(word, type)` — просмотр смыслов по типу.
**Интеграция** (`src/hybrid_model.py`): `HybridModel` объединяет геометрию (`BerkovichModel`) и
алгебру (`VectorModel`) — `explain(word)` даёт узлы дерева + тип/вектор + **адресацию** (`address`: под-адрес формы и чтения `слово#k`) одним ответом. `VectorModel`
сохраняется/загружается **целиком** (`save`/`load`: слова+признаки+типы+память в одном файле).
`place(word, type=...)` — тип как **грубый отбор** над геометрией: по умолчанию **boosting**
(совпавшие типом кандидаты идут первыми), `filter=True` — только совпавшие. `HybridModel`
сохраняется **связкой** (`save`/`load`: геометрия npz+json + алгебра JSON, общий манифест со sha256).

---

## 4. Данные (включены — работа офлайн)

Набор **уже скачан и лежит в `data/`** — проект работает без сети. Скрипты используют эти пути
по умолчанию (`ROOT` = корень проекта).

| Ресурс | Файл | Размер |
|---|---|---|
| WordNet (EN, nouns) | `data/wordnet/data.noun` (+ `data/wordnet.zip`) | 14.6 МБ |
| RuWordNet (RU, nouns) | `data/ruwordnet/ruwordnet.db` | 75.0 МБ |
| OMW-1.4 (25 языков, **без RU**) | `data/omw-1.4.zip` | 25.4 МБ |
| **RU-OMW** (русские леммы) | `data/omw-ru.tab` | 1.3 МБ |

Контрольные суммы и источники — `DATA_SOURCES.txt`. При необходимости перекачать — `scripts/fetch_*.py`.

## 5. Установка и запуск

> **Синхронизация между компьютерами** (Dropbox + Git, без архивов и ручного копирования):
> см. `SETUP.md` (для человека) и `AI_SYNC.md` (пошаговая инструкция для ИИ-агента).
> Одна команда: `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\sync.ps1`
> (или `scripts\bootstrap.ps1` при первом запуске на новой машине).

```powershell
# запускать из КОРНЯ проекта (эта папка: src/, scripts/, tests/, data/, models/)
# venv держим ВНЕ Dropbox (иначе 311 МБ уходят в облако), в проекте — junction .venv:
uv venv "$env:LOCALAPPDATA\fractal-ai-venv" --python 3.12
cmd /c mklink /J .venv "%LOCALAPPDATA%\fractal-ai-venv"
.\.venv\Scripts\Activate.ps1           # (в Dropbox uv требует UV_LINK_MODE=copy)
pip install -r requirements.txt        # или: uv pip install -r requirements.txt --link-mode=copy
pytest -q                              # тесты

# скачать данные (WordNet; при желании RuWordNet/OMW/RU-OMW)
python scripts\fetch_data.py --data-dir data
python scripts\fetch_ruwordnet.py
python scripts\fetch_omw.py
python scripts\fetch_ru_omw.py

# обучить и сохранить модель (подграф 'animal', 1000 узлов)
python scripts\run_model.py --mode train --lang en --root animal --limit 1000 --epochs 8 --out models\model_en
# классифицировать слово (позиция + категория)
python scripts\run_model.py --mode classify --out models\model_en --word "cat" --level 2
# разместить ЛЮБОЕ слово (известное -> узел; неизвестное -> индукция)
python scripts\run_model.py --mode place --out models\model_en --word "kitten" --level 2
# параллельно на разных машинах: split -> train -> merge через диск
python scripts\run_model_parallel.py --root animal --limit 1000 --k 3 --epochs 20
#   k больше ветвления корня -> иерархическое разбиение (вглубь); добавляет --hierarchical:
python scripts\run_model_parallel.py --root animal --limit 1000 --k 60 --hierarchical --epochs 20

# ПРОДУКТОВЫЙ протокол (можно отдать части на ПК БЕЗ исходников и данных): см. docs\PARALLEL.md
pip install -e ".[full]"                                  # мастер (или pip install . для воркера)
fractal-ai split --source models\model_en --k 3 --out work      # МАСТЕР: части + манифест
fractal-ai train-part --part work\part_0 --epochs 20            # ВОРКЕР (на другой машине)
fractal-ai merge --parts-dir work --out work\merged             # МАСТЕР: проверка манифеста + слияние
fractal-ai classify --model work\merged --word cat --level 2
fractal-ai geom-address --model models\model_en --word dog          # адрес узла + под-адрес формы

# РАЗДЕЛЬНЫЕ РОЛИ (и сборка поставок Master/ и Worker/ — см. docs\SUPPLIES.md):
fractal-master split ...        # мастер: split/merge/classify/place  (нужен полный стек)
fractal-worker train-part ...   # воркер: train-part/train-all/info  (достаточно numpy)
fractal-gui-master              # ГРАФИЧЕСКИЙ интерфейс мастера (split/merge/classify/place/адресация)
fractal-gui-worker              # ГРАФИЧЕСКИЙ интерфейс воркера (tkinter, без текстовых команд)
python _build\make_supply.py    # собрать папки-поставки Master/ и Worker/ (+ wheel)
python _build\make_supply.py --zip       # + worker.zip / master.zip (готовые архивы для раздачи)

python _build\make_supply.py --publish https://github.com/<user>/fractal-worker.git   # собрать и опубликовать Worker/

# ЛАУНЧЕРЫ GUI из корня (двойной клик в Проводнике; берут .venv проекта):
run_gui.bat            # обе роли во вкладках (МАСТЕР + ВОРКЕР)
run_gui_master.bat     # только окно мастера
run_gui_worker.bat     # только окно воркера
# те же лаунчеры есть ВНУТРИ поставок: Master\run_master_gui.bat, Worker\run_worker_gui.bat
# (.sh-версии — для Linux/macOS; работают из своей папки: локальная .venv -> родительская .venv -> команда)
# подробные инструкции к окнам: Master\GUI.md (мастер) и Worker\GUI.md (воркер)

# ОПЦИЯ: внешние векторы для cold-start индукции (плагин; ~350 МБ, кладём ВНЕ проекта)
#   curl -L -o "%TEMP%\glove.6B.zip" https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip
#   распаковать glove.6B.100d.txt в  %USERPROFILE%\.cache\embeddings\  (путь — src/embeddings.py)
python scripts\run_inductive.py --limit 1000 --epochs 200 --semantic glove    # cat-acc 0.030 vs 0.018 (char)
```

```powershell
# ВЕКТОРНЫЙ СЛОЙ (CLI): слова -> роли по частям речи -> вектор/память (см. §7)
fractal-ai vector-build --lang en --out models\vector_en               # словарь+признаки -> модель
fractal-ai vector-sentence --model models\vector_en --tokens "dog chase cat with bird" --cues en
fractal-ai vector-remember --model models\vector_en --tokens "dog chase cat" --label base
fractal-ai vector-recall   --model models\vector_en --tokens "dog chase cat"
fractal-ai vector-address  --model models\vector_en --word dog         # чтения (dog#k) + под-адрес формы
fractal-ai vector-build --lang ru --out models\vector_ru               # RU: adj после сущ., предлоги с/к/в
fractal-ai vector-sentence --model models\vector_ru --lang ru --tokens "собака гнать кошка с птица"
fractal-ai vector-build --lang en --words "cat,dog,bird" --verbs "see" --multilingual --out models\vector_ml
fractal-ai vector-sentence --model models\vector_ml --tokens "собака see cat"   # aliases: собака = dog

python scripts\run_diff_report.py --limit 1200 --out results\vector   # D1–D5: базис дифференций EN↔RU
python scripts\run_unilan.py --limit 1200                            # unilan: концепты (EN↔RU) + переводчики + G
python scripts\build_full_models.py --lang en                         # ПОЛНАЯ EN-модель (WordNet, ~117664 узла)
python scripts\build_full_models.py --lang ru                         # ПОЛНАЯ RU-модель (RuWordNet, ~49717)
python scripts\run_unilan.py --full                                  # ПОЛНЫЙ unilan (все концепты, ~2 мин)
python scripts\prepare_workers.py --lang en --k 20                    # нарезать ПОЛНУЮ модель на части для воркеров
python scripts\prepare_workers.py --lang ru --k 20                    #   (+ манифест; затем train-part / merge)
python scripts\prepare_workers_pos.py --lang en --k 40                # нарезка ПО ЧАСТЯМ РЕЧИ (ровнее)
python scripts\prepare_workers_pos.py --lang ru --k 20
```

```python
# векторный слой (Python API): |человек| + |мужской_пол| = |мужчина|
from src.ontology_io import load_wordnet
from src.fractal_features import ConceptFeatures, concept_feature_sets
onto = load_wordnet("data/wordnet")
cf = ConceptFeatures(concept_feature_sets(onto, ("00007846", "09624168"), {"human", "male"}))
ok = cf.vector("00007846") + cf.feature_vector("male") == cf.vector("09624168")   # True
print("|person| + |male| == |male person| :", ok)
```

Тесты: `pytest -q` → **315 passed, 1 skipped**.

> Windows-консоль (cp1251) не печатает `Γ`/кириллицу из отчётов скриптов → задан
> `PYTHONUTF8=1` в `.env` (подхватывается VS Code и отладкой). В своём терминале:
> `$env:PYTHONUTF8='1'` перед запуском скриптов.

## 6. Содержание файлов

### `src/` — ядро
| Файл | Назначение |
|---|---|
| `berkovich_line.py` | **Линия Берковича**: точки тип I/II/III, путевая метрика `d_B`, ультраметрика; `soft_*` (дифференцируемая версия) |
| `berkovich_encoder.py` | **Энкодер**: `θ`(адрес)+`ℓ`(уровень); фит к дистанции онтологии; routing-CE; `build_routes`/`build_routes_visible`; `merge_berkovich_encoders`/`split_berkovich_encoder` |
| `berkovich_model.py` | **Runnable-модель**: `save`/`load` (sha256), `classify`, `place`, `gamma_relax`, `split_into_models`/`merge` |
| `inductive_encoder.py` | **Индуктивный энкодер**: n-граммы + глосса → `(θ,ℓ)` для новых слов |
| `padic_object.py` | **PadicTree**: адрес/`d_p`/`route`/`ancestor`/`merge`/`split`/`add_child` |
| `padic_base.py` | **База p-адики**: простота (`is_prime`/`next_prime`), `choose_base` (наименьшее простое ≥ ветвления), `require_prime` |
| `padic_encoder.py` | Плоский обучаемый энкодер (A1/L1) — baseline-сравнение |
| `padic_combine.py` | Общий фрактальный оператор `W` (родитель из детей) |
| `padic_recursive.py` | Рекурсивный энкодер «листья + общее ядро» |
| `padic_opt.py` | p-адические примитивы: `vp`/`canonicalize`/STE/SGD/Adam (тип-1) |
| `padic_growth.py` | **Γ_p-релаксация** (`gamma_snap`) и **рост дерева** (`grow_tree`, остаток+MDL) |
| `concept_tree.py` | Дерево понятий (Фаза 1): адрес/`d_p`/усечение/рост, алиасы |
| `ultrametric.py` | `d_p` «первый несовпадающий разряд», LCA-уровень |
| `ontology_io.py` | Загрузка WordNet/RuWordNet (леммы, гиперонимы, глоссы, `ili`), sha256, `single_parent` |
| `baselines.py` | Baselines: random / one-hot+Euclid / co-occurrence+PCA / **Poincaré** |
| `meru.py` | **MERU-конусы** (частичный порядок/DAG), аналитический градиент |
| `semantic_vectors.py` | **Свои дистрибутивные векторы** слов из глосс (TF-IDF+SVD, офлайн; режим `--semantic glossvec`) |
| `embeddings.py` | **Плагин внешних векторов** (GloVe/word2vec `.txt`; `--semantic glove`; файл вне репозитория) |
| `parallel.py` | **Распределённый слой**: манифест частей (sha256/версии/план), `train_part`, `hierarchical_split`/`merge_by_plan` (иерархия, `k >` ветвления корня), проверки при слиянии |
| `cli.py` / `cli_master.py` / `cli_worker.py` / `runner.py` | **CLI ролей**: `fractal-master` (split/merge/classify/place) и `fractal-worker` (train-part/info); воркер-профиль **без онтологии** (см. `docs/SUPPLIES.md`) |
| `tree_ops.py` / `fsutil.py` | лёгкие операции `single_parent` и `sha256_file` (вынесены из `ontology_io`, чтобы воркер не тянул онтологию) |
| `cli.py` | **CLI `fractal-ai`**: `split` / `train-part` (воркер) / `merge` / `info` / `classify` / `place` / `geom-address` / `vector-*` (в т.ч. `vector-address`) |
| `wsd.py` | **WSD** — Lesk по глоссам; **baseline без прогона**, доступен как опция API (`classify/place(..., context, wsd=True)`) |
| `omw.py` | **OMW/RU-OMW**: многоязычные леммы → узлы EN-дерева (co-location) |
| `stage4_eval.py` | Харнесс K3: link-prediction (MRR/Hits), граф-дистанции, Spearman, bootstrap |
| `fractal_vector.py` | **Фрактальный вектор**: точные `±` на `Z_q^D` (carry-free), снап `R^D→Z_q^D`, ультраметрика `d_p`; `FractalSpace`/`FractalVector` |
| `fractal_features.py` | **Признаки понятий** (DAG + глоссы): `|понятие| = Σ |признак|`, конъюнкция сохраняется (`FeatureBasis`/`ConceptFeatures`) |
| `phrase_vector.py` | **Фразовый вектор** (роли = блоки): `|объект|+|действие|+|субъект|`, да/нет, ролевая метрика `max` (`PhraseLayout`) |
| `global_vector.py` | **Глобальный вектор `G`**: безпотерянная фрактальная грамматика с указателями (словарь форм; `encode`/`record`/`decode`/`value`, MDL) |
| `multipos.py` | **Мульти-POS типовое дерево** (`__root__→entity/action/property/manner→синсеты`): загрузка EN WordNet и RU RuWordNet, `node_type`/`type_features`, пространство имён по POS |
| `vector_eval.py` | **Proxy-оценка** векторного слоя (синонимы/гиперонимы/несвязанные, роли/актив-пассив/мешок, сжатие `G`) |
| `fractal_memory.py` | **Ассоциативная память фраз**: запись в `G` + чтение — `recall` (по ролям запроса) и `recall_superposition` (мешок, коллизия ролей) |
| `word_vectors.py` | **Слова → векторы**: лемма → синсет(ы) → признаки+тип → `FractalVector`; фабрики из EN WordNet / RU RuWordNet |
| `addressing.py` | **Адресация слов**: под-адрес формы (синонимы) + порядковый номер смысла (омонимы): `AddressedVectors` (opt-in над `WordVectors`) и **`GeometricAddressing`** (под-адрес в `PadicTree`), `form_subaddress`/`subaddress_digits` |
| `vector_scale.py` | **Масштабные агрегаты** векторного слоя (распределения `d_p`, `recall@1`) |
| `vector_model.py` | **Фасад `VectorModel`**: один объект над слоем (слова → векторы → предложения → память `G`); фабрики из EN WordNet / RU RuWordNet |
| `hybrid_model.py` | **Адаптер `HybridModel`**: геометрия (`BerkovichModel`) + алгебра (`VectorModel`) в одном доступе (`classify`/`vector`/`sentence`/`remember`/`explain`/`address`) |
| `role_parser.py` | **Роли по частям речи**: токены → `{pred, agent, patient, …}` (SVO, type-driven) |
| `role_dag.py` | **Ролевой DAG**: частичный порядок ролей, `role_set_distance` (валентность) |
| `diff_basis.py` | **Базис дифференций Δ**: взаимовычислимость `v=u+Δ`/`v−Δ=u`; `reversibility_report`; `cluster_diffs` (D2 сжатие — быстрый co-occurrence); `compress_basis`/`compression_curve` (**D2b** сжатие в генераторы); `language_frame` (каркас выборки+признаки) |
| `cross_align.py` | **D4/D4b/D5**: согласование дифференций EN↔RU (по лемме; **ILI-провайдер** `ru_offset_map`/`align_by_ili` по EN-offset); **D5** якоря по offset + точная композиция (`anchor_pairs`/`compose_en_from_ru`/`cross_lingual_report`) |
| `unilan.py` | **Слой `unilan`** (EN↔RU): `UniLan`/`build_unilan_concepts` — **концепты** (общий ILI-ключ `ili:<pos>:<offset>`) + языковые **переводчики** (слово↔концепт) + **`G` над концептами**; `shared_feature_sets`/`build_unilan` — общий базис на словах |

### `scripts/` — запуск и данные
| Файл | Назначение |
|---|---|
| `run_model.py` | **CLI**: `train`/`classify`/`place`/`info` |
| `run_model_parallel.py` | Параллельное обучение под-моделей + слияние через диск |
| `run_stage4_k3v2.py` | **K3-v2** протокол (EN/RU/масштаб), замороженный критерий |
| `run_stage4_berkovich*.py` | Прогоны: базовый/router, база `q`, DAG, full-WordNet, параллель |
| `run_stage4_meru.py` | MERU-конусы vs Poincaré vs Беркович |
| `run_stage4_growth*.py` | Рост (синтетика/реальный остаток) |
| `run_stage4_noleak.py` | Честный no-leak (routing из видимого графа) |
| `run_stage4_tie.py` | tie EN↔RU |
| `run_stage4_omw.py` | Многоязычная привязка (OMW + RU-OMW) |
| `run_inductive.py` | Индукция: char vs char+gloss |
| `run_vector_eval.py` | **Фаза 6** — proxy-оценка векторного слоя (реальный WordNet + контролируемый набор) |
| `run_vector_scale.py` | Масштабный прогон векторного слоя на полном WordNet (агрегаты `d_p`, `recall@1`) |
| `run_vector_growth.py` | Рост памяти/`G` под нагрузкой (кривая объём → коллизии/`recall@1`/`ref_share`) |
| `run_sentence_demo.py` | End-to-end: реальные слова → роли (по частям речи) → вектор → память/поиск |
| `run_sentence_eval.py` | Скоринг предложений: синоним/модификатор/перестановка/несвязанные (proxy) |
| `run_generator_eval.py` | Сравнение генераторов признаков: one-hot vs hashed (свойства предложений/памяти) |
| `run_sentence_serialize.py` | Сериализация предложений в `G`: сжатие фразы в программу указателей |
| `run_sentence_reconstruct.py` | Реконструкция из `G`: указатель → форма → слова (round-trip, со-локация) |
| `run_sentence_demo_ru.py` | RU end-to-end (RuWordNet): слова → роли (`adj_pos=post`) → вектор → `G` → слова |
| `run_mdl_eval.py` | MDL «указатель vs инлайн»: экономика сжатия `G` (порог повторов, `min_ref_size`) |
| `run_batch_demo.py` | Сводный отчёт EN+RU: роли/модификаторы/`G`/реконструкция одной командой |
| `run_corpus_eval.py` | Крупный корпус: тысячи предложений → `G`/память; сжатие/`recall` от объёма (`--features` top-K, `--save`) |
| `run_feature_curve.py` | Кривая «размерность признаков (top-K) ↔ свойства/`recall@1`» |
| `run_vector_demo.py` | Демо векторного слоя на реальных словах (слова → предложения → память) |
| `run_diff_report.py` | **D1–D5**: прогон базиса дифференций EN↔RU (разложение, сжатие, якоря, композиция) → `results/vector/diff_report.txt` |
| `run_unilan.py` | **unilan**: чисто понятийный слой (концепты EN↔RU + переводчики + `G`) → `models/vector_unilan/` + отчёт; `--full` — по всей онтологии |
| `build_full_models.py` | **Полные языковые модели**: EN/RU из полных онтологий (без лимита) → `models/model_<lang>_full` |
| `prepare_workers.py` | **Подготовка к воркерам**: `hierarchical_split` полной модели → `work_<lang>_full/part_*` + манифест |
| `prepare_workers_pos.py` | **Нарезка по частям речи**: каждое типовое поддерево отдельно → `work_<lang>_<type>/` |
| `run_stage4_combine.py`/`run_stage4_recursive.py`/`run_stage4_invariants.py` | combine / рекурсия / инварианты |
| `fetch_*.py` | Скачивание WordNet / RuWordNet / OMW / RU-OMW |

### `tests/` — 48 файлов тестов
Град-чеки, инварианты, capability, save/load, co-location, рост, WSD и векторный слой
(`test_fractal_vector`, `test_fractal_features`, `test_phrase_vector`, `test_global_vector`,
`test_multipos`, `test_vector_eval`, `test_fractal_memory`, `test_word_vectors`, `test_vector_scale`,
`test_vector_model`, `test_hybrid_model`, `test_role_parser`, `test_cli_vector`, `test_role_dag`,
`test_diff_basis`, `test_cross_align`, `test_addressing`).

### `models/`
| Каталог | Что это |
|---|---|
| `models/model_en/` | demo-модель (EN, `animal`, 1000 узлов): `model.npz` + `model.json` (sha256) |
| `models/model_en_v2/` | обученная EN-модель после цикла split→train(40 эп)→merge (1001 узел) |
| `models/model_ru/` | RU-модель (RuWordNet, корень `144174-N` «животное», 451 узел → 452 после слияния) |
| `models/model_unilan/` | **двуязычная**: EN-дерево (`animal`, 1000 узлов) + леммы OMW/RU-OMW, `lang="multi"` |
| `models/vector_unilan/` | **слой `unilan`**: `unilan.json` — концепты (общий ILI-ключ) + переводчики (`scripts\run_unilan.py`); генерируется, в git не версионируется |
| `models/model_en_full/` | **полная EN-модель** (WordNet, 117664 узла; `scripts\build_full_models.py`); генерируется, не версионируется |
| `models/model_ru_full/` | **полная RU-модель** (RuWordNet, 49717 узлов); генерируется, не версионируется |

Собрать/пересобрать двуязычную модель (EN-дерево + леммы ita/fra/nld/pol + RU):

```powershell
python scripts\build_unilan.py --root animal --limit 1000 --epochs 40 --out models\model_unilan
# проверить: «cat», «кошка», «кот», «gatto», «chat» → тот же/соседний узел
python -m src.cli classify --model models\model_unilan --word кошка
```

> **Важно:** `unilan` — это **не** слияние EN- и RU-моделей. У WordNet и RuWordNet разные id узлов,
> поэтому `merge` таких моделей смысла не имеет. В `unilan` русские леммы привязаны к EN-синсетам
> через межъязыковые соответствия (OMW-1.4 + `omw-ru.tab`), т.е. язык — это алиас узла.

## 7. Результаты (сводка; подробно — в отчётах основного репозитория)

> Полный свод протоколов, чисел и честных статусов утверждений — `docs/EVALUATION.md`;
> критерий оценки link-prediction — `docs/K3_V2_CRITERION.md`.

- **K3-v2 (frozen, EN; 5 сидов; `docs/K3_V2_CRITERION.md`)**: 1000 узлов, q=83. Честные пары
  **равной информации**:
  · (A) no-leak `berk_visib` 0.1265 vs `poincare` 0.0656 → dMRR=+0.061, CI95_low=+0.030 ⇒ **WEAK**
    (drho=−0.031) — то есть в честном режиме Беркович **слегка** впереди Poincaré по MRR;
  · (B) oracle `berk_oracle` 0.2469 vs `poincare_oracle` 0.8744 → dMRR=**−0.628** ⇒ **FAIL**,
    но drho=**+0.450** (Spearman у Берковича много выше).
  Legacy-сравнение `berk_oracle vs poincare` (+0.181) ⇒ PASS — это **НЕЧЕСТНО** (протекающая
  модель против честной) и в отчёте помечено явно. Вывод: прежний «PASS над Poincaré» держался
  на неравной информации; честно — WEAK (MRR) при заметно лучшей Spearman-корреляции.
  **RU (RuWordNet, 942 узла, q=53)**: та же картина — (A) **WEAK** (+0.032, CI +0.013),
  (B) **FAIL** (−0.668) при `drho`=**+0.562**, legacy +0.172 (нечестно).
  **Масштаб (EN, 3000 узлов, q=149)**: картина та же — (A) **WEAK** (+0.023, CI +0.008),
  (B) **FAIL** (−0.748) при `drho`=**+0.438**, legacy +0.074 (нечестно).
- **K3-v2.1 (протокол без утечки уровня)**: `--protocol v2.1` = **полное ранжирование** (кандидаты —
  все узлы). EN, 300 узлов: `berk_visib` 0.0617 vs `poincare` 0.0601 → dMRR=+0.002, CI95_low=−0.009
  ⇒ **WEAK (ничья)**; `berk_oracle` 0.0964 vs `poincare_oracle` 0.0684 → dMRR=+0.028, CI +0.023
  ⇒ **PASS**. Вывод: вердикт **зависит от набора кандидатов** — поэтому протокол заморожен и
  печатается в отчёте (`protocol=…`, колонка `eval%`). Вариант «кандидаты по train-глубине»
  вырожден (`eval%=0`): у ребёнка held-ребра уровень в train-графе не определён.
- **Параллельное обучение/слияние** (продуктовый слой, `docs\PARALLEL.md`): части самодостаточны,
  слияние точно **внутри** частей (`max|Δd_B| ≈ 9e−16`); между частями `d_B = ℓu+ℓv+2` (первый разряд
  различается). Число частей `k` — любое вплоть до `max_parts`; при `k >` ветвления корня включается
  **иерархическое разбиение** (`hierarchical_split`/`merge_by_plan`): дерево раскрывается вглубь,
  промежуточные предки становятся свежими внутренними узлами, а их **леммы/глоссы переносятся
  планом** из манифеста ⇒ `classify` работает. `run_model_parallel.py` печатает joint / parallel /
  **oracle-внутри-частей** MRR — чтобы «parallel+merge ≥ joint» не смешивалось с гарантией.
- **Рост + Γ_p**: синтетика — *unit-проверка* (ρ≈0.993–1.000, причём при **меньшем** числе узлов:
  13 вместо 15 при `λ=0`). **Реальный остаток (измерено на крупных сэмплах)**: `m=13 → ρ=0.574`,
  `m=74 → ρ=0.889`, `m=130 → ρ=0.462` (прогон ≈6 c). **Найденная и устранённая причина прежнего
  провала**: сплит всегда целился ровно в `q` групп, а при `q ≫ фактического ветвления` это
  кластеризует «по значениям расстояний» и выигрышного разбиения нет вовсе (рост стоял на 1 узле)
  ⇒ теперь перебирается **арность** `k ∈ {2,3,q}`. Плюс: `_dp_from_nodes` векторизована (заливка
  блоков `[S_v×S_v]`, `O(Σ|S_v|²)` вместо `O(nv·m²)`), селектор сэмпла берёт **крупнейшее** поддерево
  (`--max-items`), есть `--beam`. MDL работает: при `m=74`, `λ=0.05` → 9 узлов при ρ=0.878 (≈10× меньше
  узлов почти без потери ρ). «Мягкий остаток» (лист = тип III, `--ell`) — **опция** (см. §8).
  Остановка — hold-out (`--val-frac`, `cost_val`); Γ_p: 95.6% → 0% (цена Δfit = +0.217).
- **Индукция** (`--split node`, честно): cat-acc = 0.018 (char) / 0.006 (char+IDF-глосса), флаг
  `--morph` (аффиксы/компаунды) **не помогает** (0.000); `recall@10` = 1.7%/3.3% при случайном выборе
  узла ≈ 0.1%, но тривиальный baseline категории — **0.321**. Свои дистрибутивные векторы из глосс
  (`--semantic glossvec`, TF-IDF+SVD, offline) дают `dcat=+0.000` при покрытии 16% ⇒ **in-repo
  семантика не спасает**, а **внешние GloVe-6B-100d** (`--semantic glove`, плагин) дают
  `node-acc 0.000→0.011`, `cat-acc 0.018→0.030` (в 1.7×) при покрытии 62.8% — сигнал работает,
  но до majority (0.321) далеко: узкое место — постановка, а не признаки. Выводы: (i) в `place()` добавлен флаг
  `allow_inductive=False` (индукция помечается `confidence="low"`), (ii) **сначала точный lookup** по
  OMW/RU-OMW (`BerkovichModel.attach_multilingual`, нормализация `_`↔пробел), индукция — только
  fallback для слов без онтологической связи.
- **EN↔RU co-location**: через **RU-OMW** (omwn `wikt-rus`; ключ — offset EN-синсета) RU-леммы
  привязываются к EN-узлам (`attach_from_tab`) ⇒ «кошка»/«cat» → **один узел**. Покрытие на
  подграфе `animal`: 184/800 узлов (**23.0%**), 267 RU-лемм, **82 авто-пары**, найденные также
  в RU-дереве (раньше — 15 хардкод-пар). Post-hoc **tie не работает**: при `merge` под общий
  корень `d_B(EN,RU)` эквивалентов **растёт** (2.52 → 5.19 на 82 реальных парах) — разряд группы
  доминирует ⇒ нужны **общие узлы** (co-location), а не tie-член.
- **DAG (подграф `animal`, 600 узлов)**: много-родительских узлов=6; редукцией `single_parent`
  отброшено 6/605 рёбер (**0.99%**), но `Spearman(G_tree, G_dag)=+0.59` — **37% пар** меняют
  дистанцию. Link-prediction MRR на held DAG-рёбрах: `random` 0.100, `poincare` 0.109,
  **`berk_tree` 0.155**, **`berk_dag` 0.305** ⇒ дерево-редукция теряет ~половину MRR — это
  **граница** метода, а не «DAG решён».
- **MERU (DAG-конусы)**: при **равной** информации `meru(dag)` MRR=0.200 vs `poincare` 0.109 (train);
  на полном графе `meru_oracle` 0.4265 vs `berk_oracle` 0.2727 (**MERU сильнее Берковича**), а
  `poincare_oracle` 0.8412 — **сильнее обоих** по ranking-MRR. Т.е. по MRR Беркович уступает
  Poincaré/MERU; его преимущество — Spearman (см. выше).

### Векторный слой — proxy-оценка (Фаза 6)

Контекстного корпуса/бенчмарка нет (как и для WSD), поэтому — **proxy-метрики свойств**
представления (скрипт `scripts\run_vector_eval.py`): реальный WordNet (golden-кластер «человек»)
+ контролируемый набор фраз.

| проверка | метрика | значение | ожидание |
|---|---|---|---|
| синоним/co-location | `d_p` | **0.000** | 0 |
| гипероним (`man→adult`, `male person→person`, `boy→male person`) | `d_p` | **0.095** (`q⁻¹…q⁻⁴`) | `0 < d` |
| несвязанные (человек ~ `animal`) | `d_p` | **1.000** | `> гиперонима` |
| монотонность `syn ≤ hyper ≤ unrel` | — | **true** | — |
| перестановка ролей (агент↔пациент) | `d_p` | **0.008 (>0)** | `> 0` |
| актив/пассив (те же роли) | `d_p` | **0.000** | 0 |
| мешок слов | `d_p` | **0.000** | 0 (коллизия) |
| сжатие `G` | доля указателей | **3/11 ≈ 0.27** | `> 0` |

Вывод: представление различает роли и гиперонимию, инвариантно к поверхностному порядку
(актив = пассив) и **не вырождается в мешок слов**; глобальный `G` переиспользует подформы
(указатели). Это **свойства представления**, а не качество на естественном тексте.

### Векторный слой — масштабный прогон (полный WordNet)

`scripts\run_vector_scale.py --limit 1500` (подвыборка синсетов EN; признаки = глоссы+леммы с
наследованием DAG + тип):

| метрика | значение |
|---|---|
| синсетов в выборке / лексикон | **2653 / 10174** |
| гиперонимы: `frac_distinct` (`n=1631`) | **1.00** (`v_q` median **148**, mean 843) |
| кросс-типовые: `frac_distinct` (`n=2000`) | **1.00** (`v_q` median **0**, mean 0.5, max 2) |
| память `recall@1` (300 фраз) | **0.97** |
| память `recall@5` | **1.00** |
| память под шумом (агент→гипероним, `n=180`) | **0.88** |
| `G`: доля указателей | **300/1200 = 0.25** |

Вывод: и гиперонимы, и кросс-типовые пары **различимы всегда** (`frac_distinct = 1.00`).
Типовые признаки выровнены вперёд (`_prioritize`), поэтому кросс-типовое различие всегда лежит в
**ведущем блоке** (`v_q ≤ 2`), а гиперонимное — **глубже** (`v_q` median 148): **тип — строго
грубейший разряд**, порядок `syn ≤ hyper ≤ unrel` соблюдён. Прежнее «hyper `frac_pos = 0.39`» было
**артефактом float-underflow** (`q^(-v_q)` при `q≈10177` и большом `v_q` → `0.0`); метрику
исправили — считаем `v_q`, а не float-расстояние. Ассоциативное чтение устойчиво к дрейфу:
замена филлера его гиперонимом даёт `recall@1 = 0.88`, а `recall@5 = 1.00`.

**RU (RuWordNet `N/V/A`, `--lang ru --limit 1500` → 2615 синсетов):** гиперонимы `frac_distinct`
**0.997** (`v_q` median 1541), кросс-тип **1.00** (`v_q` median 0, max 1), память `recall@1`
**0.95**, под шумом **0.86**, `recall@5` **1.00**, `G` **0.25**. Картина согласована с EN:
тип — грубый разряд, гипероним — тонкий; чтение устойчиво к дрейфу (единственное отличие —
5/1817 гиперонимных пар в RU имеют совпавшие признаки: `frac_distinct = 0.997`).

**Рост памяти под нагрузкой** (`scripts\run_vector_growth.py --n 3000 --limit 1500`): объём
600→3000 фраз — `collisions = 0`, `recall@1 = 1.00`, `ref_share = 0.25` на **всех** чекпойнтах.
Память масштабируется линейно без деградации (различные концепты ⇒ различные векторы), `G`
стабильно сжимает каждую фразу в один указатель (1 узел из 4). Оценка памяти **векторизована**
(матрично, ранжирование по `v_q`), поэтому объём в тысячи фраз считается быстро. Коллизии
возможны лишь при повторах фраз или совпавших векторах концептов.

**Реальные предложения end-to-end** (`scripts\run_sentence_demo.py`): «dog chase cat» →
`{pred:chase, agent:dog, patient:cat}` → вектор (support ≈138) → память; `recall@1 = 1.0`
(4 предложения: непереходное «bird fly» → `{pred:fly, agent:bird}`; модификатор «big dog chase cat»
→ `agent = [big, dog]`, support 165).

**Скоринг предложений** (`scripts\run_sentence_eval.py`): от «dog chase cat» — синоним (другая лемма
синсета) `d_p = 0.000`; модификатор «big dog chase cat» `d_p > 0`; перестановка «cat chase dog»
`d_p > 0`, **а мешок слов `bag_d = 0`** (коллизия); несвязанное «man see woman» `d_p > 0`. Все 5
проверок — **true**: слой различает роли/модификаторы, инвариантен к синониму и НЕ вырождается в
мешок слов. Плюс **доп. роли**: «dog chase cat **to/with/in** bird» → `recipient`/`instrument`/
`location = bird` (`d_p > 0`).

**Генераторы (one-hot vs hashed)** (`scripts\run_generator_eval.py`): **оба** режима сохраняют
свойства слоя — синоним `d_p = 0`, перестановка `d_p > 0` при мешке `= 0`, модификатор `> 0`,
`recall@1 = 1.0`, коллизии слов `= 0`. Различие — «размазанность»: плотные генераторы дают первое
различие уже в разряде 0 (`perm_dp = 1.0`), one-hot — глубокое (`≈ 6e-32`); для **ранжирования**
оба эквивалентны.

**Сериализация предложений в `G`** (`scripts\run_sentence_serialize.py`): после записи в `G` каждое
предложение сжимается в **один указатель** (`program nodes 1` из 4; `mean prog/form = 0.28`), новое
предложение переиспользует общие слоты (`pred = chase`) как указатели; всё **безпотерянно**
(`value(decode(prog)) == value(form)`).

**Реконструкция из `G`** (`scripts\run_sentence_reconstruct.py`): из указателя (`program nodes 1`)
разворачивается форма (`value(decode) == value`, безпотерянно) и **восстанавливаются слова** — с
точностью до **со-локации** (`dog → canis familiaris`, `see → realise`: тот же синсет). Память по
ролям возвращает нужное предложение (`recall@1`, `d_p = 0`).

**RU end-to-end** (`scripts\run_sentence_demo_ru.py`, RuWordNet, `adj_pos='post'`): «собака гнать
кошка» → `{pred:гнать, agent:собака, patient:кошка}` → вектор → `G` → **слова восстановлены**
со-локацией (`собака → пес`, `кошка → кошачий хищник`), `lossless`, `recall@1 = 1.0`. (Составной
слот с модификатором «кошка большой» в одно слово не сворачивается — ожидаемо.)

**MDL «указатель vs инлайн»** (`scripts\run_mdl_eval.py`): словарь (`S` записать + `R` ссылок) против
инлайна (`R·S`); выгода с **2-го повтора** (`R* = ceil(S/(S−1)) = 2`). На корпусе 12 предложений
(4 формы × 3) — `inline 42` узла против `словарь 12` (`ref_share = 1.0`); порог `min_ref_size` выше
размера формы ломает сжатие (`m = 3` → 15 узлов).

**Батч-демо EN+RU** (`scripts\run_batch_demo.py`): одной командой — обе модели (EN WordNet +
RU RuWordNet): роли, модификаторы (EN `pre` → `agent = [big, dog]`; RU `post` →
`patient = [большой, кошка]`), запись в `G`, безпотерянная реконструкция (со-локация) и `recall@1`
— корректно для **обоих** языков. Плюс **доп. роли**: EN «… **with** bird» → `instrument = bird`;
RU «… **с** птица» → `instrument = птица` (со-локация, `lossless`).

**Крупный корпус** (`scripts\run_corpus_eval.py --n 3000 --limit 1500 --features 300`): лексикон
глоссов `dc = 10178` **ограничен top-300** (`cap_features`) ⇒ `n = 3000` считается легко (при
полном `dc` это было тяжело). `distinct` **1505/3000**, `G` **3547 форм**, `prog/form = 0.25`,
`recall@1 ≈ 0.42…0.57` (совпадающие предложения неразличимы — recall по метке ограничен долей
дублей). Слоты `G` хранят только блок роли (≈ в `|roles|` раз меньше ⇒ легче хэши/память).

**Кривая признаков (`--features K`)** (`scripts\run_feature_curve.py`, M=400): свойства слоя
(синоним `=0`, перестановка `>0` при мешке `=0`, несвязанные `>0`) **сохраняются при любом `K`**
(даже `dc = 30`); `recall@1 ≈ frac_unique ≈ 0.4` — ограничен **долей дублей**, а не размерностью.
Вывод: **top-K признаков безопасен** для свойств (dim-кап не ухудшает), а `dc ≈ 100` уже достаточен
для такого набора слов.

## 8. Ограничения (честно)
- no-leak режим — паритет/край с Poincaré; routing из видимого графа не помогает (был утечкой).
- Полный WordNet (82k узлов) — только minibatch, качество низкое (под-обучение).
- Индукция: семантика лишь при известной глоссе (для совсем новых слов — внешние эмбеддинги).
- EN↔RU: совпадение точного синсета не гарантировано (гранулярность WordNet vs Wikt-OMW).
  Наивный `merge+tie` **не сближает** эквиваленты (`d_B` растёт 2.52→5.19) — правильный путь
  co-location (общие узлы) через RU-OMW; покрытие RU-OMW на `animal` — 23%.
- WSD (`src/wsd.py`, Lesk) — **baseline без измерения**: доступен как опция API
  (`classify/place(..., context=..., wsd=True)` — при заданном контексте выбирается один синсет,
  запись помечается `"wsd": "lesk"`), но качество проверить нечем — нужен контекстный корпус
  (SemCor), которого в сборке нет.
- DAG: дерево-редукция (`single_parent`) отбрасывает multi-parent рёбра (0.99% рёбер в подграфе,
  но **37% пар** меняют дистанцию) ⇒ `berk_tree` теряет ~половину MRR против `berk_dag`; нативный
  частичный порядок умеет только MERU (конусы). Полисемия на уровне API поддержана (`classify`
  возвращает все синсеты, `place(k)` — top-k), но выбор одного смысла = WSD (см. выше).
- Рост: измеренная ρ сильно зависит от сэмпла (**0.46…0.89**) — на реальном остатке рост **приближает**
  структуру, а не воспроизводит точно. Прежние «плоские» результаты объяснялись жёстким сплитом ровно
  на `q` групп (теперь перебирается арность `k ∈ {2,3,q}`) и слишком мелким сэмплом. Пер-листовой
  «мягкий остаток» (`--ell`, тип III, замкнутая форма + MDL-порог) **снижает стоимость, но снижает ρ**
  (0.704 против 0.889; 3 узла против 86) ⇒ для ранжирования он **не нужен** и по умолчанию выключен.
- Индукция: честно — **хуже majority** по категории (0.018/0.006 против **0.321**); морфологические
  токены (`--morph`) и IDF-глоссы не помогают. **Внешние GloVe-векторы** (плагин `src/embeddings.py`,
  `--semantic glove`, файл вне репозитория) поднимают cat-acc до **0.030** и дают первую ненулевую
  точность узла — но **ниже majority**: узкое место — постановка (точный узел среди ~1000), а не признаки.
  Причина структурная: глосса — атрибут **узла** (при сплите по узлам недоступна, при сплите по леммам
  даёт утечку). В API: `allow_inductive=False`, `confidence="low"`, сначала lookup OMW/RU-OMW.
- Межъязыковые якоря (D5): алгебра переноса точна **всегда** (`frac_exact = 1.00`), но
  **безпотерянная со-локация** ограничена покрытием ILI-моста (`cov_ru = 0.18` → `frac_lossless = 0.45`
  на подвыборке `--limit 1200`); вне якорей связь EN↔RU не определена (нужен полный offset-мост /
  co-location, а не post-hoc tie).

## 9. Источники и лицензии данных
WordNet (Princeton, WordNet License); RuWordNet (CC BY); OMW / Wiktionary (`CC BY-SA`).

