# Dense Granite topology preparation

This is an offline CPU tool for the pinned llama.cpp `b12199` backend. It captures the actual
`ggml_tensor::src` dependency graph during one decode, including shared weight references. The
Python preparation step passes that graph to the existing Rust `koff topo-export` planner.
It does not replace the runtime scheduler or claim a speed improvement.

The supported input profile is deliberately narrow: little-endian GGUF v3, `architecture=granite`,
dense attention/FFN layers, tied token embedding/output, and F32/F16/Q4_0 tensors. MoE, hybrid,
unknown tensor sets/types, duplicate or overlapping tensors and incompatible shapes are rejected.
The chosen Granite artifact has 40 blocks and 362 tensors.

The recorded acceptance capture is from **Linux x86_64 host CPU**, using the pinned backend, and
contains **1900 dependency DAG nodes / 362 weights**. The earlier exploratory count of 1771 referred
only to scheduled callback nodes; it is not the final dependency graph. This is not an Android ARM
trace. ARM execution can use different packing nodes and allocations, so host first-use placement
and logits identity do not establish an ARM performance benefit. Phone acceptance is a separate check.

Build on Linux/WSL, from the repository root:

```sh
cmake -S native/tools/gguf-trace -B /path/to/trace-build \
  -DLLAMA_DIR=/path/to/llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build /path/to/trace-build --target koffient-gguf-trace koffient-gguf-parity -j 2
cargo build --manifest-path native/Cargo.toml -p koffient-cli --release
python -m pip install -e './tooling[dev]'
```

The CMake target rejects a different backend commit and disables GPU backends. Runtime capture uses
two CPU threads, context 4096, batch 128, K q8_0, V f16 and flash attention off. It loads a model as part
of offline preparation; the subsequent tensor copy uses 64 KiB buffers and never makes a full weight
copy in Python RAM. Header parsing is capped at 64 MiB and trace JSON at 64 MiB.

Prepare a new file from an existing, recorded build:

```sh
python -m koffient_tooling.gguf_layout \
  --input /path/to/source.gguf --output /path/to/new-topology.gguf \
  --expect-sha256 SOURCE_SHA256 \
  --trace-bin /path/to/trace-build/koffient-gguf-trace \
  --parity-bin /path/to/trace-build/koffient-gguf-parity \
  --koff-bin /path/to/native-target/release/koff \
  --results /path/to/preparation/results
```

`--results` must contain the successful parent build in `builds.jsonl`. The new transform inherits
its source/revision, refers to its build ID and has a new file SHA/recipe. It never overwrites an
existing model or report. `--trace` optionally reuses a saved trace only when the source hash,
trace executable hash, backend commit and complete tensor inventory match. A fresh staged-output
capture must also exactly match the entire planned capture, including operations and dependencies;
a self-consistent supplied hash is insufficient.

The pipeline checks the DAG for cycles, missing/duplicate dependencies and missing weights; the
Rust planner performs deterministic topological sorting and first-use placement. Python validates
every returned placement against the DAG and tensor sizes. Tensor bytes are copied without
dequantization or requantization. Both the physical tensor blocks and GGUF directory records move:
b12199 requires directory entries to follow physical offset order. GGUF key/value metadata,
tokenizer/chat template, per-tensor names/shapes/types and their raw quantized bytes remain unchanged.

Before publishing, the pipeline rereads every output tensor and checks SHA-256, verifies metadata
and descriptor identity independent of directory order/offset fields, rehashes the input, and runs
a real CPU load/decode on the staged output, then runs the mandatory numerical parity probe below.
The report `<output>.layout.json` and raw build evidence bind source, trace executable, trace,
backend commit, Rust planner, plan, tensor identities and parity result. The exporter script used
for the build is copied into its raw evidence directory. Evidence and the serializable build record
are prepared before publication; failure to link either file or append the build record rolls back
both links belonging to this invocation. Existing or concurrently replaced files are preserved.

The numerical probe can also be run independently for an additional audit:

```sh
/path/to/trace-build/koffient-gguf-parity \
  /path/to/source.gguf /path/to/new-topology.gguf /path/to/new-parity-result.json
```

The parity probe compares all float logits bit for bit at 96 decoding steps over three fixed text
fixtures and checks the greedy token IDs. It streams the first run's logits to a temporary file,
keeps only one vocabulary-sized comparison buffer, and refuses to overwrite results. A failed
probe retains its scratch file for diagnosis. Its report binds source/output SHA-256 before and
after comparison, the full backend revision and parity executable SHA-256; the transform record
also records the report SHA-256. This is numerical equivalence evidence, not a
language quality or throughput benchmark.

Use the existing `model package` and `koffient_tooling.koff` stages on the transformed build. The
package and embedded KOFF metadata carry `granite-topological-first-use-v1` and the layout evidence;
the KOFF payload is the already reordered GGUF. Keep its `.layout.json` proof report alongside the
container's provenance and license sidecars.

```sh
KOFF_BIN=/path/to/native-target/release/koff python -m pytest tooling/tests/test_gguf_layout.py -q
```

These tests run the real Rust planner on small GGUF fixtures, verify byte/metadata identity and
build provenance, and reject mismatched hashes/revisions, cycles, missing weights, invalid ranges,
alignment and noncanonical directory order, forged reusable traces, unbound parity reports and
injected publication/evidence failures. They do not download models. The real Granite trace,
CPU decode, logits parity and SDK/Core KOFF smoke are separate artifact acceptance checks.

Physical layout alone does not determine llama.cpp's RAM placement: its CPU backend copies and
may repack tensors into its own buffers. Measure load time/page faults and decode performance
separately before claiming a benefit from the file arrangement.
