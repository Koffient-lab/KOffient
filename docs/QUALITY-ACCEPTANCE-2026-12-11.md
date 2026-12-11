# Контроль качества перед приёмкой

План зафиксирован до запуска 11 декабря 2026. Основная модель — Granite 4.0 1B.
Сравниваем исходный BF16 GGUF с выбранным Q4_0 рецептом (включая таблицу токенов Q4_0)
на одном CPU backend llama.cpp b12199. У исходника K/V f16; у выбранной конфигурации
K q8_0 / V f16; flash attention выключен в обоих случаях. GPU layers явно 0.

Фиксированный набор: первые 100 примеров каждого из bfcl-en, bfcl-ru и jsonschema
из существующих версионированных наборов проекта — всего 300 запросов на вариант.
Промпты, порядок примеров, greedy sampling и лимиты ответа совпадают; SHA подвыборок,
версии данных, модельные хеши и команды сервера записывает существующий harness.

Рабочий порог этой проверки: снижение доли правильных ответов не более 5 процентных
пунктов отдельно на каждом из трёх наборов. Ошибки запроса/разбора считаются ошибками.
Порог не изменяем после получения результатов. Это инженерный порог на фиксированной
выборке, а не утверждение статистической эквивалентности или гарантия всего качества.
При сравнении дополнительно указываем размер выборки, интервалы и изменившиеся ответы.

Эта проверка оценивает рецепт модели и KV-настройки через llama-server на CPU хоста.
Она не заменяет проверку `.koff → Rust → KMP` и измерения телефона. Host quality
ниже выполнено на parent GGUF SHA `0e0bedea…68c`. Первые original-layout KOFF
содержали его побайтно. Финальный topology KOFF `b2039015…8be97cc` содержит
другие GGUF bytes, SHA `7060e2b3…87a1d56`: связь с parent доказана полной
tensor/metadata identity и SHA-bound parity 96 decode steps. Это не полный
quality run на финальном reordered файле и не заявление об одинаковых GGUF bytes.
Парные времена хоста не выдаются за ускорение на Android.

Запуск: `quality run`, labels `acceptance-20261211-bf16` и
`acceptance-20261211-q4-kq8`, результаты в `C:/koffient-work/results/quality.jsonl`,
логи в `C:/koffient-work/results/app-acceptance-2026-12-11/quality-*.log`.
Результат первых трёх наборов проверен независимым пересчётом 600 исходных ответов.

## Результат BFCL / JSONSchema на CPU хоста

| Набор | BF16, правильных / n (Wilson 95%) | Q4 + K q8_0 (Wilson 95%) | Δ, п.п. | Парный bootstrap 95%, п.п. | Потеря / улучшение | Порог |
|---|---|---|---:|---|---:|---|
| BFCL EN | 89/100 (81,37–93,75%) | 90/100 (82,56–94,48%) | +1 | −3…+5 | 2 / 3 | PASS |
| BFCL RU | 51/100 (41,35–60,58%) | 50/100 (40,38–59,62%) | −1 | −5…+3 | 3 / 2 | PASS |
| JSONSchema | 90/100 (82,56–94,48%) | 88/100 (80,19–93,00%) | −2 | −6…+2 | 3 / 1 | PASS |

Bootstrap: 200 000 парных повторов, seed 20261211; единица выборки — пример.
Exact two-sided McNemar p: 1,0 / 1,0 / 0,625 соответственно. Эти интервалы и
p-values описательные: отсутствие значимого различия не доказывает эквивалентность.
В частности, нижняя граница JSON −6 п.п. не доказывает популяционную
неухудшаемость в пределах 5 п.п. **Заданный инженерный порог на фиксированной
выборке выполнен**, общий вывод обо всём качестве модели из него не следует.

Аудит повторно посчитал все оценки существующими scorer/checker, проверил
уникальные IDs, их порядок, pair keys, strata и subset SHA, одинаковые параметры
кроме объявленного K cache, отсутствие invalidated/повторно выбранных запусков.
Фактические файлы моделей и llama-server прочитаны и сверены по SHA-256;
все 12 полей tokenizer, включая chat template, побайтно совпали. Build record
квантованной модели ссылается на тот же BF16 SHA. Числа prompt tokens совпали
для каждой пары. Сам harness не сохранял wire payload каждого запроса:
промпты восстановлены из закреплённых данных и IDs, их хэши сохранены отдельно.
Запись `tooling_commit=cb17ba7-dirty` означает локальные изменения; это не
герметично воспроизводимый опубликованный коммит.

| Подвыборка | SHA-256 |
|---|---|
| BFCL EN, RFCB BFCL v3 `a6b4896` | `4278b8352c362cf092aed4ca3dea67f7325ea4c062e2deea8da6ef0f14520669` |
| BFCL RU, RFCB BFCL v3 `a6b4896` | `db1863e4f7224668271c01150776ba78d3c029b06b5329d0c6c98bbb5aca0d74` |
| JSONSchemaBench `5bd0f46` | `1165db9994eac61db5b0320005a1006c4f6d3674b8809e9cb41adb4fe91a7a6a` |

Источник обеих моделей:
`hf:ibm-granite/granite-4.0-1b@6a7381ba1f54d684ff508d991aeb7dc580157103`.
BF16 SHA `b00e568e076ca68c055c051990c9338c3ddf025145595513fe0b0cfee6a8be64`;
selected SHA `0e0bedea8378b70def3922970ff02dda68ae91ee2bd4154a31235963ed94768c`.
CPU engine b12199 / commit `372dc5c`, server SHA
`26f942409862276c2a19e784af4892ce0c9cdfec68d740ad2d9f9b2b753b903c`.
Локальная среда аудита: Python 3.11.9, NumPy 2.4.6.

Всего изменился текст или tool calls в 25 / 34 / 78 парах соответственно;
изменение текста не равно потере правильности. В каждом BFCL-наборе есть
13 irrelevance, 20 multiple, 24 parallel и 43 simple. EN irrelevance вырос
10→13/13, а parallel снизился 19→17/24; RU irrelevance снизился 10→8/13,
parallel вырос 7→9/24. Это частично компенсирующиеся изменения, скрытые
общей долей. JSON: Glaiveai2K 53→53/53; Github_easy 37→35/47.

Request errors и unparsed-server errors: 0 во всех шести запусках.
В BF16 RU один ответ `RU_irrelevance_153` достиг max_tokens; selected —
без truncation. JSON scorer допускает извлечение JSON из окружающего текста;
полный `json.loads` всего тела успешен в 99/100 BF16 и 100/100 selected.
JSON schema violations: 9→12, один BF16 ответ не содержал JSON.
Низкая абсолютная BFCL RU точность 50% остаётся ограничением выбранной модели,
даже при выполненном относительном пороге.

Воспроизводимый аудит:

```powershell
& C:/koffient-work/venv/Scripts/python.exe tooling/experiments/quality/audit_acceptance_20261211.py --work-dir C:/koffient-work
```

Машинные доказательства: `results/app-acceptance-2026-12-11/quality-independent-audit.json`
и `quality-paired-differences.jsonl` (полные исходные ответы всех изменившихся пар).
В audit JSON записаны SHA сырых answers, входных записей и самого скрипта.
Это CPU host model-quality, **не телефонный runtime benchmark**.

## Дополнение плана: инструкции и контекст — до запуска

Зафиксировано 11 декабря 2026 после аудита BFCL/JSON, до новых inference runs.
Те же неизменённые BF16 и selected Q4 файлы, CPU b12199, `-ngl 0`, greedy,
ctx 4096, K/V f16 у baseline и K q8_0 / V f16 у selected, flash attention off.
Не более двух single-slot servers по 8 threads одновременно. Для каждого
нового набора сохраняется **тот же порог Δ ≥ −5 п.п.**, отдельно от прежних
результатов; неуспех не маскируется средним и не меняет порог.

1. IFEval EN и RU: первые 50 примеров существующего детерминированного loader
   на язык, strict prompt accuracy, max_new_tokens 1280 (штатный task limit).
   Labels `acceptance-20261211-instructions-bf16` и
   `acceptance-20261211-instructions-q4-kq8`. Сохраняются subset SHA, IDs,
   исходные ответы, ошибки, truncation и парные расхождения.
2. Синтетический retrieval/context набор: 50 фиксированных запросов (25 EN,
   25 RU), по 10 на длины полного chat prompt 128 / 512 / 1024 / 2048 / 3072
   tokenizer tokens. Позиция единственного needle циклически start / mid / end;
   у каждого примера уникальный заранее заданный код. Требуется ответ ровно этим
   кодом после удаления внешних пробелов; max_new_tokens 64. Никакого grammar
   constraint. Это локальный синтетический тест, не стандартный benchmark.
   Набор и его SHA публикуются до генерации ответов; у обоих вариантов
   сверяются одинаковые входные тексты, token IDs и фактические prompt counts.

Различия tokenizer counts, обрезка входа или request failure явно фиксируются;
ошибочные/обрезанные ответы не исключаются из доли. Парные результаты всех
дополнительных наборов получены; исправление найденной ошибки RU checker и
пересчёт тех же ответов описаны ниже. Порог и подвыборки не менялись.

Контекстные входы зафиксированы `2026-12-11T05:57:42Z` до inference:
`results/app-acceptance-2026-12-11/context-v1/inputs.json`, SHA-256
`2133749aa19bafe6ca78616707458cd99fc582250d2e918397cd945447724e5f`.
Файл включает все messages, rendered prompts и token IDs: по 10 запросов на
каждую точную длину, 25 EN / 25 RU, позиции start/mid/end = 16/16/18.
Filler — явно повторяющиеся нейтральные слова; тест изолирует поиск кода и
не измеряет понимание естественного длинного текста. Позиция needle относится
к блоку records внутри prompt, а не к началу всего chat template.

Команды дополнительного прогона (исторические labels не повторять в том же
results directory; новый прогон должен сохранить прежние доказательства):

```powershell
$py = 'C:/koffient-work/venv/Scripts/python.exe'
$models = 'C:/koffient-work/models/granite-4.0-1b/6a7381b'
& $py -I -m koffient_tooling quality run --work-dir C:/koffient-work --model "$models/granite-4.0-1b-bf16.gguf" --tasks ifeval-en,ifeval-ru --limit 50 --servers 2 --threads 8 --gpu-layers 0 --kv-cache-type f16 --kv-cache-type-v f16 --flash-attn off --label acceptance-20261211-instructions-bf16
& $py -I -m koffient_tooling quality run --work-dir C:/koffient-work --model "$models/granite-4.0-1b-q4_0-emb-q4_0-imat-ffn_down-q4_0.gguf" --tasks ifeval-en,ifeval-ru --limit 50 --servers 2 --threads 8 --gpu-layers 0 --kv-cache-type q8_0 --kv-cache-type-v f16 --flash-attn off --label acceptance-20261211-instructions-q4-kq8
# Повторный rescore требует нового output directory; ниже путь выполненного прогона.
& $py tooling/experiments/quality/rescore_ifeval_20261211.py --work-dir C:/koffient-work --output C:/koffient-work/results/app-acceptance-2026-12-11/ifeval-rescored-morph3-seed0
& $py tooling/experiments/quality/context_acceptance_20261211.py --output C:/koffient-work/results/app-acceptance-2026-12-11/context-v1 --run
```

Для нового synthetic artifact команда `context_acceptance_20261211.py --output
<new-directory> --prepare-url <running-pinned-server-url>` только применяет
template/tokenizer, без generation; `--run` затем проверяет hashes моделей,
сервера и всех входов, создаёт два CPU server pool последовательно и сохраняет
полные answers, provenance, ошибки и paired failures. Существующие ответы не
перезаписываются. Compileall и Ruff correctness прошли. Первоначальный preflight
IFEval использовал английский технический текст и оказался недостаточным для RU:
его латинские символы удалялись до вызова морфологии. Теперь preflight использует
настоящие кириллические словоформы и отсутствие checker dependency прерывает запуск.

## Итог IFEval и исправление checker

| Набор | BF16, правильных / n (Wilson 95%) | Q4 + K q8_0 (Wilson 95%) | Δ, п.п. | Парный bootstrap 95%, п.п. | Потеря / улучшение | Порог |
|---|---|---|---:|---|---:|---|
| IFEval EN | 40/50 (66,96–88,76%) | 38/50 (62,59–85,70%) | −4 | −14…+6 | 4 / 2 | PASS |
| IFEval RU, исправленный checker | 20/50 (27,61–53,82%) | 20/50 (27,61–53,82%) | 0 | −14…+14 | 6 / 6 | PASS |

Это strict prompt accuracy: засчитывается соблюдение всех ограничений примера.
Exact McNemar p EN 0,6875, RU 1,0; bootstrap 200 000 повторов, seed 20261211.
Широкие интервалы не доказывают популяционную неухудшаемость в пределах 5 п.п.
Абсолютные 40% RU остаются ограничением модели, несмотря на выполненный
относительный порог. Одинаковая доля RU скрывает шесть потерь и шесть улучшений.

Аудит выявил ошибку инфраструктуры: upstream RU processor оставлял `morph=None`
при отсутствии optional `pymorphy2`, затем десять ответов каждого варианта
получали `AttributeError: NoneType.normal_forms`. Harness превращал checker
exception в обычный ноль. Поэтому первоначальные **17/50 и 16/50 недействительны**
как RU quality metrics. Исходные ответы/records не перезаписывались; два eval ID
добавлены в `results/invalid.jsonl` с причиной. Старый
`quality-instructions-independent-audit.json` сохранён как свидетельство дефекта,
его RU scores и общий флаг PASS не используются для приёмки.

Исправлен init: [pymorphy3 2.0.6](https://pypi.org/project/pymorphy3/2.0.6/),
словарь `pymorphy3-dicts-ru==2.4.417150.4580142`, `dawg2-python==0.9.0`;
language detector seed закреплён на 0. Все **те же 200 сохранённых ответов**
пересчитаны без нового inference, новых промптов, изменения лимитов или budget.
EN scores не изменились; RU исправились IDs `3732`, `2871`, `2034` у BF16
и `3109`, `3732`, `2871`, `2034` у selected. Checker exceptions после исправления: 0.
Новые runs с checker exception теперь имеют `n_checker_errors`, получают
failed status; raw answers сохраняются, а `latest_ok`/валидатор исключают
невалидную метрику. Проверки этого поведения и реальной кириллической морфологии
включены в тесты.

Для EN и RU выбран один и тот же список 50 IDs из IFEval `843295a`; subset SHA
`c3043a182270b7669e59c9eff9b40b8190d4f6c401e6369e379670f4f44463ab`.
Тексты разных языков различаются: reconstructed inputs SHA EN
`84cb586c6aba79c8b93341e7022ce541d5a3174d828ea78458b98b11fb6063c6`, RU
`60f97bfa7f592c2024acd714f43e418582d5d69ae2e845dd5728b242d8868161`.
Внутри каждой baseline/selected пары совпали IDs, порядок, prompts и prompt counts.

Truncation EN: 1 BF16 (`1908`) / 2 selected (`1908`, `2736`);
RU: 3 BF16 (`337`, `2180`, `201`) / 5 selected (`1996`, `295`, `2304`, `3186`, `1480`).
Ответы не исключались; оценены сохранённые тексты штатным strict checker.
Request/unparsed errors и server restarts: 0. Max prompt+completion у BF16
1388 EN / 1491 RU, ниже ctx 4096.

Авторитетный corrected report:
`results/app-acceptance-2026-12-11/ifeval-rescored-morph3-seed0/report.json`, SHA
`a18e856d5c1d0f8c24451b094574cbe529a4357a0ce88a8d504be62f8458d5d7`.
Рядом отдельные corrected answers с original score/detail, paired failures,
`corrected-task-records.jsonl` с `evaluation_method=saved-output-rescore-no-inference`,
snapshots исходников checker и их SHA, hashes файлов словаря и исходного аудита.
Corrected records не добавлялись как новые inference runs в `quality.jsonl`.
Первый технический rescore без фиксации detector seed тоже сохранён отдельно;
его scores совпали с окончательными.

## Итог синтетического context/retrieval

BF16 **50/50**, selected **50/50**, Δ 0 п.п. — PASS заданного порога.
На каждой длине 128/512/1024/2048/3072: 10/10 у обоих; EN 25/25, RU 25/25,
все три позиции needle пройдены. Ошибок, truncation, server restarts и расхождений
фактических prompt counts нет. До генерации обоих вариантов проверены полные
rendered prompts и token IDs; независимый stdlib audit пересчитал exact-code scores.

Wilson 95% каждого варианта: 92,86–100%. Эмпирический парный bootstrap даёт
[0,0], потому что в этих 50 парах нет ни одного расхождения; это вырожденный
интервал, а не доказательство отсутствия различий на новых задачах. Повторяющийся
нейтральный filler делает этот тест узким; он не доказывает понимание произвольного
длинного текста или качество при длине больше 3072 входных токенов.

Доказательства в `results/app-acceptance-2026-12-11/context-v1/`: `inputs.json`,
`run-provenance.json`, `verified-inputs-*.json`, `answers-*.jsonl`, `summary.json`,
`independent-audit.json`. Повторный read-only аудит: `audit_context_outputs_20261211.py
--directory <new-copy-of-context-directory>` (существующий audit не перезаписывается).

Всего выполнено **450 пар / 900 model answers**: BFCL EN/RU и JSONSchema по 100,
IFEval EN/RU и synthetic context по 50. Все шесть фиксированных наборов выполнили
заранее заданный инженерный порог. Повторный scoring не является новым model answer.
Вывод относится к CPU host parent model/config; финальный topology artifact
связан tensor identity/parity, а телефонные runtime/UX/latency доказательства
приведены в отдельном `PHONE-QA-2026-12-11.md`.

## Переносимый пакет доказательств

В release bundle `koffient-mvp-20261211/evidence/quality/` включены ровно
900 исходных answers из 12 inference runs, десять исходных task records,
фиксированные benchmark/context inputs, accepted audits и отдельный corrected
seed-0 rescore. Исторические 943 runs и пользовательские чаты не включены.
Старый RU audit находится в `historical-invalid/`; два недействительных metrics
перечислены в `INVALID-original-ru-metrics.jsonl`. Повторённый текст ответов
в derived/comparison evidence не считается новым inference.

`manifest.json` содержит относительные пути и SHA всех 51 evidence files,
связь HF source → BF16 → parent Q4 → quality, а также ссылки на pinned
reproduction, topology identity/parity и финальные KOFF provenance/LICENSE.
SHA manifest: `a399eb8501821247d47549e4821d475cc2bd02812f9adcb263bf588afe1c08df`.
Исходные records сохранены без изменения; встречающиеся в них старые машинные
пути заменяются для навигации переносимыми ссылками из manifest, а не правкой
исторических записей.

Проверка из любого рабочего каталога, Python 3.9+ без внешних dependencies:

```text
python <bundle>/evidence/quality/verify.py
```

Проверено: SHA всех включённых файлов и небольших связанных provenance,
ровно 12 runs / 900 original answers, уникальные IDs внутри каждого run.
Хэши самих APK/AAR/модели проверяет общий release inventory. Экспортёр:
`tooling/experiments/quality/bundle_quality_20261211.py`; py_compile и Ruff PASS.
После окончания inference собственных acceptance llama-server/helper процессов
не осталось; сторонние процессы и пользовательская GPU-задача не завершались.
