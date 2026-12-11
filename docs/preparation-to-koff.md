# Подготовка модели: исходник → GGUF package → KOFF

`python -m koffient_tooling.koff` завершает существующий конвейер подготовки:
принимает каталог, созданный `model package`, и вызывает Rust `koff pack-gguf`.
Результат — `.koff`, `.koff.provenance.json` и `.koff.LICENSE`. Передавать и хранить
нужно все три файла. Готовые GGUF не требуется повторно конвертировать или квантовать.

KOFF 0.3 здесь — контейнер с проверяемыми границами секций и CRC. Вложенный GGUF
побайтно совпадает с исходным пакетом: нет дополнительного сжатия, квантования
или перестановки тензоров на этапе упаковки. Без отдельного зарегистрированного
layout-преобразования provenance указывает `original-gguf`. Если подготовленный
package содержит layout evidence, wrapper сохраняет заявленную policy и её hashes;
это не является утверждением об ускорении inference. Топологическое размещение
внешних весов ONNX — отдельный конвейер `native/tooling/pack_onnx_topology.py`.

## Завершить уже подготовленный пакет

В Linux/WSL, из корня репозитория, после установки Rust 1.100.1:

```bash
python3 -m venv "$HOME/koffient-preparation-venv"
"$HOME/koffient-preparation-venv/bin/python" -m pip install -e tooling
cargo build --locked --manifest-path native/Cargo.toml --release -p koffient-cli

"$HOME/koffient-preparation-venv/bin/python" -m koffient_tooling.koff \
  --package /mnt/c/koffient-work/release/qwen3-0.6b-q4_k_m-tied \
  --output /mnt/c/koffient-work/koff-release/qwen3-0.6b.koff \
  --koff-bin "$PWD/native/target/release/koff" \
  --expect-source hf:Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca \
  --expect-sha256 7771b2cc9e84b173ad853efc499a822e115a3d3f288b552307f5e9dcac31cb41

native/target/release/koff inspect /mnt/c/koffient-work/koff-release/qwen3-0.6b.koff
native/target/release/koff validate /mnt/c/koffient-work/koff-release/qwen3-0.6b.koff
```

`--expect-*` — необязательные внешние ожидаемые значения. Их полезно брать из
утверждённой карточки модели; хэш выше относится ровно к указанному локальному
Qwen package. Для другой сборки укажите её хэш. Wrapper всегда проверяет хэш
из `manifest.json`, даже без этих параметров. На Windows с нативно собранным
`koff.exe` работает тот же Python-модуль с Windows-путями. Linux ELF-бинарник
следует запускать из WSL, а не передавать Windows Python.

## Полный существующий конвейер

Следующий пример для PowerShell показывает подготовку Qwen3 с нуля в **новой**
рабочей папке. Нужны существующие окружения Python (`venv` с установленными
`tooling` и `huggingface_hub`, `venv-convert` с requirements конвертера), исходники
llama.cpp и CPU-сборка `llama-b12199-cpu-x64`, содержащая `llama-server.exe` и
`llama-quantize.exe`. История исходного конвейера находится в
[tooling/README.md](../tooling/README.md). Он пока использует Windows-имена
исполняемых файлов; новый этап KOFF переносим между ОС.

```powershell
$prep = 'C:/koffient-work/reproduce-qwen-koff'
$py = 'C:/koffient-work/venv/Scripts/python.exe'
$converter = 'C:/koffient-work/venv-convert/Scripts/python.exe'
$llama = 'C:/koffient-work/llama.cpp'
$engine = 'C:/koffient-work/host/llama-b12199-cpu-x64'
function Invoke-Prep {
    & $py @args
    if ($LASTEXITCODE -ne 0) { throw 'Preparation failed; inspect results/builds.jsonl' }
}
if ((git -C $llama rev-parse HEAD).Trim() -ne '372dc5ca157276beb6c67b2e92477e8d662e964a') {
    throw 'Expected llama.cpp b12199 source revision'
}
$engineVersion = & "$engine/llama-server.exe" --version 2>&1
if ($LASTEXITCODE -ne 0 -or ($engineVersion -join ' ') -notmatch 'build 12199, commit 372dc5c') {
    throw 'Expected llama.cpp b12199 CPU executable'
}
Invoke-Prep -m koffient_tooling model fetch --work-dir $prep --repo Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
Invoke-Prep -m koffient_tooling model convert --work-dir $prep --source-dir "$prep/sources/qwen3-0.6b/c1899de" --name qwen3-0.6b --outtype f16 --python $converter --llama-cpp $llama
Invoke-Prep -m koffient_tooling model tie-output --work-dir $prep --input "$prep/models/qwen3-0.6b/c1899de/qwen3-0.6b-f16.gguf"
Invoke-Prep -m koffient_tooling model quantize --work-dir $prep --input "$prep/models/qwen3-0.6b/c1899de/qwen3-0.6b-tied-f16.gguf" --type q4_k_m --threads 4 --engine-dir $engine
Invoke-Prep -m koffient_tooling model package --work-dir $prep --model "$prep/models/qwen3-0.6b/c1899de/qwen3-0.6b-tied-q4_k_m-tied.gguf" --role fallback --quality-label=
```

`Invoke-Prep` останавливает пример после ошибки. `fetch` фиксирует ревизию и исходные
SHA-256, `convert` записывает версии конвертера и Python-пакетов, последующие шаги
связываются через `results/builds.jsonl`. `package` переносит происхождение,
рецепт, лицензию, хэш и имеющиеся измерения в `manifest.json`.

Затем в WSL выполните команду нового этапа выше, заменив `--package` на
`/mnt/c/koffient-work/reproduce-qwen-koff/release/qwen3-0.6b-q4_k_m-tied` и выбрав
новое имя `--output`. Если проверяется воспроизведение утверждённого артефакта,
оставьте ожидаемый SHA; несовпадение должно остановить выпуск. CPU-конвертация и
квантование могут потребовать память порядка размера исходных весов. Ограничение
памяти этапа упаковки не относится к этим более ранним операциям.

## Воспроизведение выбранного Granite

11 декабря 2026 повторно выполнены pinned Hugging Face fetch, конвертация BF16 и
квантование Q4_0 в новом каталоге `C:/koffient-work/reproduce-granite-20261211`.
Восемь входных файлов конвертера совпали с исходными SHA. Получены точные хеши:

- BF16: `b00e568e076ca68c055c051990c9338c3ddf025145595513fe0b0cfee6a8be64`;
- selected Q4: `0e0bedea8378b70def3922970ff02dda68ae91ee2bd4154a31235963ed94768c`.

Команда из корня репозитория (PowerShell):

```powershell
& C:/koffient-work/venv/Scripts/python.exe tooling/experiments/preparation/reproduce_granite.py `
  --work-dir C:/koffient-work/reproduce-granite-new `
  --historical-results C:/koffient-work/results `
  --imatrix C:/koffient-work/models/granite-4.0-1b/6a7381b/granite-4.0-1b-imatrix-c400.gguf `
  --converter-python C:/koffient-work/venv-convert/Scripts/python.exe `
  --llama-cpp C:/koffient-work/llama.cpp `
  --cpu-engine-dir C:/koffient-work/host/llama-b12199-cpu-x64
```

Рабочий каталог должен быть новым. Скрипт проверяет commit, SHA конвертера и
квантователя, версии Python-зависимостей, источник и итоговые веса; при расхождении
завершается ошибкой. Результат — `reproduction.json` и отдельная история builds.

Калибровочная матрица — фиксированный вход размером 5 337 504 байта, SHA
`d77c112eab261cb098456f3ba8ba7ff42143bcd182c1501d0ba1d6984efaf33d`.
Она была вычислена 18 ноября на CUDA и **не пересчитывалась** в этом прогоне.
Новая подготовка использовала только CPU; воспроизводимость заявляется от
исходных весов плюс этой матрицы. Для воспроизведения точного файла нужно
передавать матрицу вместе с её исходной build-записью. Новый CPU-пересчёт imatrix
может дать другую калибровку и требует отдельной оценки качества.

## Проверки и память

Wrapper отклоняет неизвестную ревизию (принимается `hf:owner/repository@40hex`),
отсутствующую лицензию, неизвестный SHA-256, несовпадение размера/хэша и выход
имени файла за каталог пакета. Затем Rust потоково упаковывает и валидирует
контейнер; wrapper независимо вычисляет SHA всего контейнера и его payload и
сверяет последний с исходным SHA. Так обнаруживается и изменение весов между
первой проверкой и упаковкой.

Чтение весов ограничено блоками 64 KiB; модель не загружается целиком в Python
или Rust. Метаданные ограничены 4 MiB на файл. Временный контейнер создаётся
рядом с результатом; публикация через hard link не копирует веса второй раз и
не перезаписывает существующие файлы. Нужна файловая система с hard links
(например, NTFS/ext4). При обычной ошибке собственные промежуточные файлы
удаляются. После аварийного завершения процесса могут остаться staging-файлы;
без `.provenance.json` набор не считается завершённым.

Внутрь KOFF записывается optional metadata section 5: model id/name, source/revision,
license/hash, recipe, payload SHA/size, tokenizer/chat-template references и runtime
settings. Binary manifest и версия 0.3 не меняются. Rust проверяет SHA payload в том
же потоковом проходе, что и CRC. Нормализованная схема `--manifest-input` и правила
совместимости описаны в [ADR 0002](adr/0002-optional-model-metadata.md).

Provenance содержит исходный package manifest, его SHA, лицензию и её SHA,
исходный/вложенный SHA весов, смещение и размер payload, SHA контейнера и
исполняемого packer, SHA исходника wrapper. Это проверяемая цепочка локальных
артефактов, а не криптографическая подпись правообладателя. Wrapper не делает
повторный запрос в Hugging Face и не доказывает заявленную лицензию независимо
от исходного package. Самостоятельно созданный manifest не заменяет `fetch`
и сохранённую историю builds.

Для `file.layout.policy=granite-topological-first-use-v1` package должен содержать
source/trace/backend/planner/plan/tensor-identity SHA256, полный backend commit,
alignment и число перемещённых тензоров. `package.py` переносит evidence из
зарегистрированного `build.layout`; wrapper проверяет форму и сохраняет объект
в sidecar `payload.layout_evidence` и embedded `runtime.layout_evidence`.
Фактическую перестановку и tensor parity доказывает отдельный exporter; wrapper
не подменяет эту проверку и не назначает layout по одному имени файла.

После reorder SHA файла меняется. `measured.quality`, `measured.speed` и
`runtime.min_ram_mb_measured` относятся только к **точному SHA нового payload**;
без собственных измерений они остаются пустыми / `null`. Новый блок
`measurement_provenance` явно содержит subject SHA, отдельные флаги наличия
quality/speed/memory и `own_measurements_absent`. `parent_evidence` даёт SHA
исходного payload, build IDs, ссылки и доступные hashes layout/parity reports,
а также ссылки на исходные quality/runs records. Числа родителя не копируются
и не выдаются за новый phone benchmark. Исторические пояснения runtime —
рекомендации прежней подготовки, их scope указан отдельно.

Wrapper переносит этот блок во встроенный `runtime.measurement_provenance`
и проверяет совпадение subject/parent SHA с payload/layout. В sidecar поле
`preparation.wrapper_tensor_reordering=false` относится только к работе
wrapper; фактическое изменение source layout описано в `payload.layout` и
`layout_evidence`. Alignment контейнера выбирается как минимум 4096 и не меньше
объявленного layout alignment. Существующие KOFF и sidecars не перезаписываются.

## CI

[verify.yml](../.github/workflows/verify.yml) запускает Rust fmt/test/clippy,
Python suite вместе с настоящим Rust packer, ONNX original/topology inference
parity, C++ policy tests, KMP/Android unit tests, release AAR/APK и lint. Actions
закреплены SHA; backend — llama.cpp `b12199` (`372dc5ca157276beb6c67b2e92477e8d662e964a`),
JDK 21, SDK 36, NDK `29.0.14206865`, CMake `3.31.6`, Rust `1.100.1`, Python `3.11.9`.
GPU и телефон для CI не требуются. Полные веса и наборы качества не скачиваются:
GGUF интеграционный тест CI использует структурный fixture, не модель для inference.
Наличие workflow не означает, что удалённый CI уже выполнен: требуется публикация
ветки и реальный запуск GitHub Actions. Локальные проверки записываются отдельно.

```bash
KOFF_BIN="$PWD/native/target/release/koff" python -m pytest tooling/tests -q
python native/tests/test_topology_integration.py --koff-bin "$PWD/native/target/release/koff"
```
