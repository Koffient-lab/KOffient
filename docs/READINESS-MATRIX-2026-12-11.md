# Матрица готовности Koffient MVP — 11 декабря 2026

**Локальная техническая приёмка MVP §3 — PASS для кандидата 7 на OnePlus 9R.**
Подтверждена цепочка подготовки → `.koff → Rust Core → llama.cpp → KMP → Android`:
7/7 загрузок, 20/20 warm ответов, offline, screen-off generation, восстановление
истории и освобождение памяти. Все шесть наборов host quality, всего 450 пар,
выполнили заранее заданный budget. Обе найденные формы избыточной записи
большого кеша устранены; короткие продолжения дают unload 417–568 ms,
полезный длинный snapshot сохраняется и восстанавливается. Итоговый cleanup
занял 431 ms, RSS снизился до 106240 KiB, сервис завершён.
Результаты прежних сборок сохранены отдельно. Численный SLA из ТЗ не задан.
Организационные пункты о ветках и утверждении контрактов людьми остаются
отдельно открытыми; технический PASS не означает закрытия всего ТЗ.

Источник критериев — [KoffientMVP_TS_v.1](https://docs.google.com/document/d/1rg7tVwruyLjp3D-74L4S0ods1yPowLkiTPVN8NITMQM/edit),
прочитан через Google Docs 11 декабря 2026; modified time документа
`2026-10-29T16:48:10.035Z`. Локальная копия с индексами абзацев:
`C:/koffient-work/ci-verify/original-spec.txt`. В §5.1 прямо допускается GGUF;
ONNX не является обязательным runtime для выбранной LLM. ТЗ требует минимум
50–100 прикладных запросов и p50/p95 задержки, но **не задаёт численных порогов
TTFT, tok/s, RAM или допустимой потери качества**. Перечень первых четырёх
показателей §5.4 в самом ТЗ помечен как предварительный, требующий обсуждения.
Рабочий порог качества
определён отдельно до нового прогона и не выдаётся за цитату из ТЗ.

PASS ниже относится только к указанному доказательству. «Частично» означает,
что код/артефакт есть, но обязательная проверка или часть контракта отсутствует.

| Критерий ТЗ | Реализация / файлы | Проверенное доказательство | Статус и что осталось |
|---|---|---|---|
| §3, §5.1: конкретная задача, модель, источник, лицензия, tokenizer, Android и backend | `docs/models/SELECTION.md`, `granite-4.0-1b.md`, `sdk-runtime-requirements.md`; `docs/adr/0001-gguf-container.md` | Выбран Granite-4.0-1B, source revision `6a7381ba…`, parent GGUF SHA `0e0bedea…`, финальный reordered GGUF `7060e2b3…`; llama.cpp b12199; OnePlus 9R / Android 12 / ARM64. В карточках есть кандидаты и ограничения. | **PASS для фиксации выбора.** Карточки — существующая работа команды; их прежние изменения не переписывались. |
| §3, §5.2: воспроизводимая Python-подготовка, версии, источник/лицензия/хэши | `tooling/koffient_tooling/{builds,package,koff}.py`; `tooling/experiments/preparation/reproduce_granite.py`; `docs/preparation-to-koff.md` | Новый work directory: pinned HF fetch 12 файлов, 8 conversion inputs с совпавшими SHA, CPU BF16 conversion дал исходный `b00e…be64`, CPU Q4 quantization дал selected `0e0b…68c`. Package→KOFF + provenance/LICENSE проверены отдельно, payload byte-identical. | **PASS воспроизведения source + фиксированного calibration input.** Importance matrix с SHA `d77c…af33d` повторно использована; исходная calibration исторически CUDA и заново не пересчитывалась. Сегодня GPU не использовалась. Evidence: `reproduce-granite-20261211/reproduction.json`, `reproduce-granite.log`. |
| §4.1: опубликованный byte layout, header/directory, версия, endian, flags, u64 offsets/lengths/alignment | `docs/koff-format.md`; `native/crates/koffient-format` | KOFF 0.1/0.2 ONNX сохранён; KOFF 0.3 имеет явные GGUF/llama enum, header 64 B, directory entries 48 B. Rust pack/inspect/validate настоящих моделей прошли. | **PASS для контейнера.** Это бинарный контейнер, не переименованный архив. |
| §4.1, §5.2: model manifest: version/source/backend/payload/tokenizer/chat/runtime/checksum | `Manifest`, `metadata.rs`, GGUF metadata; `koff.py`; `docs/adr/0002-optional-model-metadata.md` | Новые Granite/Qwen KOFF содержат noncritical section 5 с id/name, source/revision, licence/hash, recipe, payload SHA/size, tokenizer/chat references и runtime. CRC и SHA проверены потоково; 6 новых Rust tests; прежний reader принял новый Granite. | **PASS для встроенного контракта.** Источник/лицензия являются зафиксированными входными сведениями, не подписью издателя. Tokenizer/template остаются в GGUF, их исполнимость проверяет backend. |
| §4.1: безопасный reader, bounds/overflow/versions/checksums, отсутствие model-sized allocation | `native/crates/koffient-format/src/stream.rs`, `tests/streaming.rs` | Bounds/corruption/overflow/cancellation и max 64 KiB reads проверены. После ARM CRC fastpath workspace 39 Rust tests + clippy PASS; Android native CRC probe 114 cases, серия семи загрузок кандидата 5 и targeted load кандидата 7 PASS. | **PASS для container reader, CRC parity и указанных phone load.** Полную семантику tensor metadata проверяет backend. |
| §4.1: pack / inspect / validate | `native/tools/koffient-cli`, `native/tests/test_gguf_cli.py` | Настоящие Granite 350M, Granite 1B и Qwen 0.6B прошли упаковку/инспекцию/CRC; round trip с SHA и отказ от overwrite/corruption проверены. | **PASS.** Команды и hashes в `docs/format-validation-2026-12-11.md`. |
| §4.1: чтение без обязательной второй полной копии весов | `KoffIndex`, `koffient-core`, native adapter | Reader использует 64 KiB; Core передаёт тот же открытый fd + offset + length. Финальный KOFF на телефоне открыт напрямую, payload offset 8192, без извлечения GGUF. | **PASS для отсутствия обязательного extraction/copy.** Это не обещание zero-copy внутри backend: repacking весов и рабочие буферы требуют RAM. Итоговый peak RAM измерен отдельно. |
| §4.1: алгоритм топологического размещения как обязательный MVP | `native/crates/koffient-layout`, ONNX integration; `tooling/koffient_tooling/gguf_layout.py` и host trace | Полный Granite DAG 1900 nodes / 362 weights направлен в Rust planner; переставлены directory entries и tensor bytes при сохранении каждого tensor. Финальный GGUF SHA `7060e2b3…87a1d56`; 34 layout tests. Обязательные 3 CPU fixtures × 32 steps: 9 633 792 float logits и 96 greedy tokens bitwise-identical, report привязан к source/output/backend SHA. Package→KOFF SHA `b2039015…8be97cc`, host Core и финальная phone серия PASS. | **PASS алгоритма, контейнера и указанного parity.** Ранний build `03934…` failed и не используется. Отдельный эффект reorder на скорость не изолирован; ускорение от него не заявляется. |
| §4.2: Rust load/run/close, backend adapter, C ABI, ownership/errors/cancel/threading | `native/crates/koffient-core`; `lab_jni.cpp`; `docs/NATIVE-ACCEPTANCE-2026-12-11.md` | 5 Rust lifecycle/FFI tests; host final topology load/run/cancel/close. На телефоне финальная связка прошла load/run/unload; Stop/cancel ранее проверены на том же native/Core коде. | **PASS контракта и интеграции.** Точная привязка прошлых и финальных phone сценариев — в PHONE-QA. |
| §6.2: KMP common API + Android actual; coroutines, ошибки, закрытие, пример | `apps/lab-android/sdk/src/{commonMain,androidMain,androidUnitTest}`; `sdk/README.md`; app consumer | `KoffientRuntime` имеет suspend load/chat/unload/close и cancel/prepare, отдельный engine thread. 8 lifecycle tests PASS; self-contained JNI AAR собран; app использует SDK project и прошёл native inference на телефоне. | **PASS для Android SDK и примера использования.** Отдельный внешний AAR consumer полезен, но не является дополнительным обязательным критерием ТЗ. |
| §6.3, §9: Compose chat, offline inference, логирование | `apps/lab-android/app`; `docs/PHONE-QA-2026-12-11.md`; `qa-candidate7-offline.json` | APK кандидата 7 `d82a4f6c…aee9f4d` + KOFF `b2039015…8be97cc` через KMP/Core ответили ровно YES при airplane=1/wifi=0/data=0. Исходная сеть 0/1/1 восстановлена и считана. OnePlus 9R / API31. | **PASS offline сценария окончательной сборки.** |
| §6.2 + запрос пользователя: ресурсы/отмена/фон/смена экрана/история | `ChatSession.kt`, `ChatStore.kt`, `InferenceService.kt`, `LabApplication.kt`, native cache policy; unit tests | **Кандидат 7, `qa-candidate7-targeted-cache.json`, все 6 фаз PASS:** fixed-prefix tail 20 пропущен, unload 568 ms; после первого необходимого recent 1485 followups +24/+48 сохраняют файл, unload 417/461 ms; cumulative 285 создаёт новый 1770. После reload все 1770 tokens переиспользованы, ответ Orion сохранён; следующий tail 24 удерживает snapshot, unload 432 ms, RSS 1329244→102168 KiB, сервис завершён. | **PASS targeted cache/resource fix.** Host boundary/mutation/fallback/receipt/plain-profile tests также PASS. Before: кандидат 5 дублировал prefix ради 20 tokens, unload 8245 ms; кандидат 6 дублировал большой recent ради 24 tokens, unload 5494 ms. Старые process-death/Stop/draft/rotation/function-reply сценарии сохраняют свою привязку к сборкам. |
| §6.2–6.3: фон, штатный профиль и завершение финального демо | `qa-speed-candidate7-background.json`, `qa-candidate7-final-cleanup.json`; `PHONE-QA` | На кандидате 7 screen-off дал 84 tokens за 7928 ms, 10,47 tok/s, `eog` при Dozing; operation 8783,01 ms. Восстановлены точные six tools из backup, system неизменён; manual `get_weather` и ответ `4` PASS, внешние действия не запускались. Последний Home: skip tail 20, unload 431 ms, RSS 1224292→106240 KiB, сервис отсутствует, Dozing; сеть 0/1/1, rotation 0/0. | **PASS окончательной сборки.** Foreground/background имеют разные cache состояния, это не причинный A/B TTFT. Synthetic QA-чаты сохранены: безопасного полного перечня их IDs нет. |
| §5.3: фиксированный набор 50–100+ запросов, ожидаемые ответы, RU/EN/JSON/instructions/context | `tooling/koffient_tooling/quality/{tasks,scorers,run}.py`; `docs/QUALITY-ACCEPTANCE-2026-12-11.md` | 450 пар / 900 answers: BFCL EN/RU + JSON по 100, IFEval EN/RU + synthetic context по 50. IDs/subset/input hashes и prompt counts проверены. Context: 25 EN / 25 RU, ровно 128–3072 токена; обе модели 50/50. | **PASS покрытия и указанного контроля качества.** Synthetic context узкий, не стандартный benchmark. RU checker исправлен пересчётом прежних outputs без нового inference. |
| §5.3: одна модель baseline vs optimized, одинаковые prompts/template/sampling, budget до результатов | `docs/QUALITY-ACCEPTANCE-2026-12-11.md`; audit/rescore scripts; acceptance raw outputs | BF16→selected: BFCL EN 89→90%, RU 51→50%, JSON 90→88%; IFEval EN 80→76%, исправленный RU 40→40%; context 100→100%. Все 6 наборов соблюли заданные −5 п.п. | **PASS инженерного порога CPU parent model/config.** 450-парный run не повторялся на final GGUF `7060…`: его связь с parent `0e0b…` доказывают tensor/metadata identity и bound 96-step parity. Статистическая эквивалентность не установлена; низкие абсолютные RU scores остаются ограничением. |
| §5.4: физический Android, cold/warm load, TTFT, tok/s, E2E p50/p95, peak RAM, размер, стабильность | `docs/PHONE-QA-2026-12-11.md`; `qa-candidate7-metrics.json`, `qa-candidate7-targeted-cache.json` | **Кандидат 7 d82a/b203**, tools `[]`: 7 model-cold load p50/p95 4214,01/4545,27 ms, ready 4270,69/4637,55 ms; 20 warm answer 2537,56/2665,55 ms, backend TTFT 118,50/140,25 ms, decode p50 10,94 tok/s. Max VmHWM серии 1429216 KiB; все 27 операций успешны. Thermal snapshots 0, батарея 33,2→33,7°C. **Stock6 same-PID reload после refresh:** load 5545,30 ms, backend 3063,8 ms, ready 6096,80 ms, prefix 1233 восстановлен. | **PASS сбора финальных метрик.** Независимый пересчёт R7 совпал. Model-cold сохраняет OS/prefix cache; warm повторяет prompt с 59 cached + 1 new tokens. Warm reload — отдельная точка без p95. Answer timer исключает начальную сериализацию/render/final fsync; это не tap-to-photon. RSS не PSS/минимальная RAM. Численного SLA нет; energy не измерена; topology effect не изолирован. |
| §6.1: GitHub Actions Rust/Python/Gradle; чистая сборка | `.github/workflows/verify.yml`; `native/README.md`; `apps/lab-android/README.md`; `docs/preparation-to-koff.md` | Rust 39 + fmt/clippy PASS. Linux Python 3.11.9: 141 tests, включая 34 layout и checker-error/RU morphology regression; Ruff/actionlint/py_compile PASS. ONNX parity пройдена; 5 action SHA проверены. Чистая Android build `clean-build-20261211-0850`: 122 tasks / 117 executed, Rust/JNI rebuilt, 51 app + 8 SDK, lint, APK/AAR PASS. Кандидат 7 заново собрал native/APK/AAR и прошёл lint; неизменённые 59 JVM tests UP-TO-DATE. | **PASS локальных проверок и clean build.** `ci-verify/final-python-suite.log` + XML, `clean-android-build.log`, `candidate7-build.log`. Реальный GitHub run не выполнялся: публикация не производилась. |
| §6.1, §7: командные ветки и утверждение контрактов участниками | Существующие remote refs, локальные ADR/spec/API документы | Ветки команды прочитаны и использованы как исходная работа; технические контракты зафиксированы в коде/docs. Коммиты/push, удалённая настройка веток/branch protections и GitHub run в этой работе не выполнялись. Утверждение контрактов названными в ТЗ людьми не получено и не подтверждено. | **Организационная часть открыта.** Локальные ADR и взаимодействие агентов не являются формальным согласованием участников. Эта строка не обнуляет проверенный технический MVP, но запрещает объявлять всё ТЗ безоговорочно закрытым. |
| §9–10: конечная воспроизводимая offline демонстрация всего Koffient | Все компоненты выше; release APK/AAR/KOFF и отчёты | Source reproduction → topology/parity → KOFF → Rust → KMP → Android, targeted cache, 7+20, offline, screen-off, stock6/demo/cleanup кандидата 7 PASS. Quality export проверяет 900 исходных answers и SHA provenance. | **PASS локального технического демо.** Полная опись передачи, source snapshot и SHA находятся отдельно в release `artifact-manifest.json`, `SHA256SUMS.txt`, `VERIFY.py`. Организационные согласования остаются отдельным открытым пунктом. |

## Кандидат 7: сохранение пригодного recent ancestor

Текущий release directory: `C:/koffient-work/release/koffient-mvp-20261211`.
Файлы APK/AAR в нём относятся к кандидату 7; исторические hashes ниже
не подменяют эту таблицу.

| Текущий артефакт в release directory | Bytes | SHA-256 |
|---|---:|---|
| `koffient-lab.apk` | 52 595 557 | `d82a4f6cdafe4a195122982413eaec28eeda58889eb65015ee4317e20aee9f4d` |
| `koffient-sdk.aar` | 4 212 874 | `fe7f808afbcf39b0cc090679c3a72f49e385c77de3ad694e3bbd86361e4f57c1` |
| `granite-4.0-1b-topology-v1-release.koff` | 922 007 680 | `b2039015f31073eb7681aa1c0f94d3a509fc887a88f3fcc98c28305708be97cc` |
| Embedded reordered GGUF, offset 8192 | 921 999 488 | `7060e2b383afb10a4d3d99879799b078d3d6f15df6a5a5073f4aa315187a1d56` |

Assemble/lint PASS за 48 s, native rebuilt; неизменённые 59 JVM tests
UP-TO-DATE, без заявления о новом выполненном JVM run.

Удержание существующего большого recent требует verified receipt неизменённого
файла, exact tokens/window/identity и суммарного продолжения ≤128 tokens.
Приоритетнее остаётся fixed-prefix gate. CPU host: snapshot 1484 tokens /
93 101 300 bytes при суммарных delta 0/23/40 сохраняет bytes/hash/stamp;
после суммарной delta 203 заменяется snapshot 1687 / 105 836 708 bytes.
Resume использует 1484 cached + 38 new tokens и возвращает ORION. Повторены
receipt/mutation/fallback и plain-profile 43+95 проверки; новый Core smoke PASS.
Evidence: `native-smoke-tools/candidate7-recent-ancestor-result.json`,
`candidate7-recent-policy-result.json`, `candidate7-core-result.json`.
Inventory `results/app-acceptance-2026-12-11/candidate7-native-probes-manifest.json`,
SHA `1c943106908514ecf966b65fdbe66df3732309801a100cb3917c5880b491ced4`,
связывает immutable source/probes/results и APK/AAR с одинаковой native library.
Дополнительный test-only R2 подтвердил накопление нескольких коротких
продолжений через unload/load: шаги 63+63 tokens дали cumulative 103 (retain)
и 166 (rewrite в 1650 tokens), каждый шаг меньше 128. Проверены cached/prompt
counts, dirty reset и file hash/stat. Result
`candidate7-recent-ancestor-r2-result.json`; manifest
`candidate7-native-probes-manifest-r2.json`, SHA
`5a427ba01c2b832007990844506116e05411cbf32ae9c5054debb5a9aee04d05`.
Production/APK не менялись, исходный inventory не переписывался.
Физический `qa-candidate7-targeted-cache.json` **PASS во всех шести фазах**:
fixed-prefix skip и recent-ancestor retention, unload 568/417/461 ms;
cumulative 285 вызывает новый 1770-token snapshot; reload переиспользует
1770 cached tokens и сохраняет ответ Orion. Следующий tail 24 удерживает файл,
unload 432 ms, RSS 1329244→102168 KiB, сервис завершён. Первая необходимая
большая запись и refresh после длинного продолжения по-прежнему стоят около
5,2 s; устранены повторные записи ради короткого совместимого продолжения.
При следующем открытии пересчитывается до 128 накопленных токенов истории,
плюс новые входные tokens. Отдельный `qa-candidate7-small-prefix.json` подтвердил,
что профиль tools `[]` с tail 111 сохраняет полезный recent 9,66 MB, unload
412 ms: политика не отключает все snapshots.

Серия `qa-candidate7-metrics.json` завершена: **7/7 model-cold и 20/20 warm
answers PASS**. Независимо проверены R7 всех восьми summary групп, разные PID
семи cold запусков, все 20 eog/27-token ответы, cache counts 59+1 и APK/KOFF
hashes. Peak VmHWM серии 1429216 KiB; warm max 1412288 KiB. Warm RSS
1185720–1392444 KiB. В отдельном stock6 targeted-прогоне наблюдался VmHWM
1433388 KiB; эти разные профили не смешиваются в одну серию. Все thermal
snapshots серии 0, батарея 33,2→33,7°C.

Одна актуальная same-PID warm reload точка — фаза `after-cumulative-reload`
в `qa-candidate7-targeted-cache.json`, PID 14016→14016: load 5545,30 ms,
backend 3063,8 ms, ready 6096,80 ms. Это один контрольный случай после
refresh, без p95 и без утверждения о причинном ускорении.

Финальные **offline, screen-off и cleanup PASS**. Offline вернул ровно YES
при сети 1/0/0, затем восстановлены 0/1/1. Screen-off на PID 21980 завершил
84 tokens с `eog` до wake: native generation 7928 ms / 10,47 tok/s,
TTFT 786 ms, operation 8783,01 ms, экран ещё Dozing. Foreground-контроль на
том же rain prompt дал 5859 ms / 14,17 tok/s, TTFT 1651 ms, operation
7579,46 ms; он использовал 43 cached + 27 new против 69 cached + 1 new
в background и был выполнен в другом процессе. Эти одиночные случаи не
доказывают причинного эффекта screen-off на TTFT или равенства скоростей.

После точного восстановления stock6 backup и неизменённого system модель
правильно показала manual `get_weather`, не выполнив внешнее действие;
демо `2+2` вернуло `4`. Последний Home/screen-off пропустил tail 20 и выгрузил
модель за 431 ms: RSS 1224292→106240 KiB, VmSwap 37396 KiB, сервис отсутствует,
экран Dozing. Сеть 0/1/1 и rotation 0/0 восстановлены и считаны. Источники:
`qa-candidate7-offline.json`, `qa-speed-candidate7-background.json`,
`qa-candidate7-final-cleanup.json`; финальный screenshot содержит synthetic
вопрос `2+2` и ответ `4`, без личных историй.

## Историческое исправление fixed-prefix duplication: кандидат 6

Новый APK SHA `04915f4fc0fc07fd01f88a7fb26d8db0bd87c95a83e5c8f0315114b661bc8fda`,
AAR SHA `82217a577b8388b338ea4b4b8bf6b9e71b55679633ab792dc20c2437c1b3c229`.
Native rebuilt, assemble/lint PASS за 52 s; неизменённые 59 JVM tests были
UP-TO-DATE, это не новый выполненный JVM run. На телефоне stock6 три short-tail
цикла 20/43/20 tokens пропустили recent write: unload 271/315/272 ms вместо
8245 ms before; followup истории вернул ровно `4`. Длинный phone сценарий
сохранил recent 1485 tokens / 93 164 036 bytes за 4159 ms, unload 4543 ms;
после возврата переиспользованы все 1485 cached tokens и вычислены 22 новых.
Но следующий idle после всего 24 дополнительных токенов снова записал весь
recent 1509 / 94 669 700 bytes за 5128 ms, unload 5494 ms. Это оставшаяся
форма повторного I/O поверх уже существующего большого recent, в отличие
от исправленного дублирования fixed prefix. Evidence:
`qa-candidate6-targeted-cache.json`. В кандидате 7 это исправлено:
verified existing recent ancestor, delta ≤128, exact tokens/window/identity
и неизменённый file receipt; старый файл сохраняется без rewrite. Fixed-prefix
gate остаётся приоритетным. Частичная серия кандидата 6 остановлена после
завершения текущего sample; финальная полная серия выполнена на кандидате 7.
KOFF `b203…` и модель не изменились.

Исправление кандидата 6 уже ограничивает skip verified неизменённым prefix
не меньше 32 MiB, совпадающими prefix tokens, коротким tail 1–128 tokens и
отсутствием history trimming. CPU host smoke подтвердил: stock6 short tail не
создаёт recent, старый short recent удаляется до checksum, resume переиспользует
1233 tokens и сохраняет ответ ORION, отсутствие fixed prefix включает fallback,
длинный 1430-token recent сохраняется и восстанавливает точный KV state.
Обычный профиль tools `[]`, prefix 43 + tail 95 tokens, по-прежнему сохраняет
recent 8 658 644 bytes. Новый JNI→Rust Core→raw/KOFF host smoke также прошёл
load/warm/chat/cancel/ownership. Evidence:
`native-smoke-tools/candidate6-recent-policy-expanded-result.json` и
`candidate6-core-result.json`. Это host evidence, **не замена phone retest
кандидата 6**.
Hash inventory нового native кода/probes/results:
`results/app-acceptance-2026-12-11/candidate6-native-probes-manifest.json`, SHA
`9822e56ff32e17e32e63a9c3d8697a0cd5e123f28b254a171b827614d4787ff8`.
В нём также сверены APK/AAR и одинаковая native library; прежний topology proof
сохранён как отдельное доказательство, без перепривязки его runtime измерений.

## Проверенные артефакты кандидата 5 и provenance

После возврата stock6 правильный `get_weather` call и ответ `4` на `2+2`
подтверждены. Первый прогрев штатных 1233 prefix tokens занял 38 733 ms;
это cache miss, а не ready 5,49 s профиля tools `[]`. Завершающий same-PID
reload без новой генерации не записал recent повторно: unload 320 ms,
RSS 1174400→99584 KiB, сервис завершён; Home/Dozing, сеть 0/1/1,
rotation 0/0. Это cleanup кандидата 5 перед исправлением, а не закрытие
найденного cache defect. В истории оставлены synthetic QA-чаты: их exact IDs
не были сохранены, поэтому удаление по приблизительному названию не выполнялось.

Проверенная историческая связка до исправления cache policy — кандидат 5 и
тот же topology KOFF `b203…`; APK/AAR ниже не являются текущими файлами release.
Parent model `0e0b…`
использовалась для 450-парного host quality run и не подменяется новым SHA.

| Исторический артефакт кандидата 5 | Bytes | SHA-256 |
|---|---:|---|
| Архив `candidate5-ui-state.apk` | 52 589 125 | `d770d7eef14839d35d5f2fd6b0ce6091c6917f339626c294b624d8d76f111722` |
| Прежний AAR, исторический hash | 4 211 041 | `cf165af9ccd78fb62b0ebab9be102118188a1e674efd532e5470f14cfea362e5` |

Native review дополнительно сверил, что JNI `.so` внутри AAR и APK совпадают.
Документированный предел интерпретации остаётся прежним: `.koff` сохраняет
переданные ему GGUF bytes, а отдельный topology exporter перед упаковкой
переставляет tensor directory/data без изменения значений весов. Ни упаковка,
ни перестановка не являются новым методом квантования.

## Историческая упаковка selected Granite до topology

Создан отдельный входной package существующей командой `model package`, поскольку
старый `release/granite-4.0-1b-q4_k_m` содержит другую квантовку. Выбранные веса
и старые KOFF не перезаписывались.

| Артефакт | Значение |
|---|---|
| Исторический результат | `C:/koffient-work/format-gguf-artifacts/granite-4.0-1b-from-package.koff` |
| Sidecars | рядом `.koff.provenance.json` и `.koff.LICENSE` |
| Источник | `hf:ibm-granite/granite-4.0-1b@6a7381ba1f54d684ff508d991aeb7dc580157103` |
| Source / embedded SHA256 | `0e0bedea8378b70def3922970ff02dda68ae91ee2bd4154a31235963ed94768c` |
| Container SHA256 | `954d3daf9f45419b87c904575d66461d13622c5590d61d09a792eff9ecf28547` |
| BF16 bytes / selected GGUF bytes / KOFF bytes | 3,267,401,504 / 921,999,488 / 922,003,584 |
| Payload offset / overhead | 4096 / 4096 bytes |
| License / text SHA256 | Apache-2.0 / `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| Host wrapper max RSS / elapsed | 21,504 KiB / 149.61 s, WSL + Windows storage; `ci-verify/granite-package-time.txt` |

SHA контейнера совпал с ранее созданным selected Granite artifact, что подтверждает
детерминированную упаковку этих входных байтов. Время подготовки включает все
integrity passes и не является измерением Android inference.

После добавления встроенных метаданных создан **новый**, отдельный
`granite-4.0-1b-with-metadata.koff` (+ provenance/LICENSE):
SHA `67625dd17bd9547c26bedf132d0cad64f5ae3bf5552341ff46356aebf65534fb`,
те же 922,003,584 bytes, offset 4096 и payload SHA. Source metadata поместились
в прежний padding. Аналогичный Qwen:
`qwen3-0.6b-with-metadata.koff`, SHA
`2930a17e0f36816e3a6baadbb079db53ce2278e0cc504a81e5cd203a0af29a9e`.
Новый reader проверил CRC/SHA, сохранённый прежний CLI принял Granite. Все
артефакты локальны; замену конкретного QA KOFF на телефоне и проверку его SHA
выполнял отдельный tester, как описано в PHONE-QA.

Финальный topology artifact:
`C:/koffient-work/format-gguf-artifacts/layout/granite-4.0-1b-topology-v1-release.koff`,
922,007,680 bytes, payload offset 8192; container SHA
`b2039015f31073eb7681aa1c0f94d3a509fc887a88f3fcc98c28305708be97cc`,
payload SHA `7060e2b383afb10a4d3d99879799b078d3d6f15df6a5a5073f4aa315187a1d56`.
Сохранены provenance/LICENSE. Source parent `0e0bedea…` связан с новым payload
через 362 per-tensor hashes и обязательный CPU logits/token parity.
Report SHA `d5f3c39698b2f93c48ae8cbb21fa4fbf29a111f30818068e94110ca98b645538`;
parity SHA `7bbf666c49497a7dc48ebc2339c01d7668cc5b4649748b8251ad6133bc34c0ce`.
Host evidence: `native-smoke-tools/topology-final-container-result.json` и
`topology-final-core-result.json`. Core smoke подтверждает load/run/cancel/close,
не качество ответов: один ответ в нём ограничен max_tokens=16, второй отменён.
`measurement_provenance` при упаковке явно помечает отсутствие собственных
quality/speed/RAM records нового SHA; parent refs не копируют цифры. Позднейшие
phone/quality evidence записываются отдельным протоколом и не меняют этот KOFF.

Python 3.11.9 проверен в отдельных Linux и Windows окружениях. Итоговый Linux
прогон с настоящим Rust CLI: 141 тест PASS; ранний Windows прогон дал 91 PASS и
3 пропуска Rust integration. Предыдущие 94 теста на WSL Python 3.14.4 — отдельный
первоначальный результат. CI закреплён на 3.11.9 / NumPy 2.4.6; NumPy 2.5.5 из
начальной среды требует Python >=3.12 и больше не используется в CI pins.

## Ограничения исторических результатов качества

Read-only анализ отделил **943 старые записи** от labels
`acceptance-20261211-*`: 767 успешных task runs, 152 успешных closeness runs,
12 failed task и 12 failed closeness. Это количество запусков, не запросов.
У выбранного SHA 30 записей: 6 CUDA, 24 CPU с несколькими настройками/labels;
их нельзя объединять в один средний результат. В частности, CPU `label=None`
даёт 11 задач, а `fa-off-kq8` — отдельные 3 задачи. Документы команды сохраняют
эти исторические результаты; они не считаются результатом нового acceptance run.

Новая acceptance серия завершена: BFCL EN/RU + JSONSchema дали 300 пар,
IFEval EN/RU и synthetic context — ещё 150 пар. Итого 450 пар / 900 answers.
Независимые аудиты подтвердили SHA/IDs/scorers и PASS заданного порога отдельно
на каждом из шести наборов. Полные интервалы, расхождения и ограничения —
в `docs/QUALITY-ACCEPTANCE-2026-12-11.md`.
Два старых RU IFEval metrics инвалидированы из-за отсутствовавшего morphology
dependency. Corrected report `ifeval-rescored-morph3-seed0/report.json` сохраняет
старые outputs и пересчёт, context подтверждён `context-v1/independent-audit.json`.

Переносимый quality export — `evidence/quality/manifest.json` внутри release
bundle, SHA `a399eb8501821247d47549e4821d475cc2bd02812f9adcb263bf588afe1c08df`.
Проверены 51 evidence file, ровно 12 inference runs / 900 original answers и
ссылки source→parent→quality→final parity. Исторические 943 runs исключены;
invalid RU metrics и corrected seed-0 rescore сохранены с разными ролями.
`python evidence/quality/verify.py` проверяет переносимые paths/SHA без модели
и без внешних dependencies. APK/AAR/model hashes относятся к общему inventory.

Исторический clean-build APK SHA `BBE4C82C8081A4D1EF425E7889A9392DCB75366DE0388422D9A210EA3DEA79DE`;
AAR SHA `21B77C5F3C66060A20DBD93BA56B24612FAC80548289A3D4CD9365319EDD0B4B`.
Лог: `results/app-acceptance-2026-12-11/clean-android-build.log`.
Это доказательство отдельной чистой сборки; её SHA не подменяют ни кандидата 2,
ни кандидатов 5–7 в phone сценариях.

## Приёмочное решение и границы

**Технический MVP §3 локально принят** в проверенной конфигурации: OnePlus 9R,
APK кандидата 7 `d82a…`, AAR `fe7f…`, KOFF `b203…`. Подтверждены обязательная
функциональная цепочка, заданный quality budget, финальные phone сценарии,
сборка и локальные checks. Обе обнаруженные формы избыточной записи большого
кеша исправлены и перепроверены. Результаты кандидатов 5–6 остаются отдельными
историческими протоколами. Полный состав передаваемого комплекта и SHA
source/evidence фиксируются отдельным release inventory, без циклического
хэша самого этого отчёта.

Это не вывод о готовности произвольного production-сценария. BFCL RU 50% и
IFEval RU 40% — реальные ограничения выбранной модели. Проверки выполнены
на одном устройстве; длительная многодневная работа, минимальный объём RAM,
энергопотребление и произвольный длинный контекст ими не доказаны. Отдельный
эффект topology на скорость не изолирован. 450-парный quality run относится
к parent модели; финальный layout связан tensor identity и 96-step parity.

Локальная приёмка технического MVP §3 не равна безоговорочному закрытию всего ТЗ.
Организационные пункты §6.1/§7 остаются открыты: удалённая настройка командных
веток и protections не выполнялась, push/GitHub run не было, согласование
названными участниками не подтверждено. Технические документы и локальные
checks не подменяют эти действия. Внешний AAR consumer и iOS не добавляются
как новые обязательные критерии: существующий app project уже потребляет SDK.
