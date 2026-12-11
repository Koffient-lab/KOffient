# Format integration validation, 2026-12-11

Source base: `origin/koffient-format`, commit `286fc14`. Changes were developed in
`C:/koffient-work/format-gguf-integration`, an isolated detached worktree, then the
native source/docs were imported into the primary workspace on 2026-12-11.
Existing primary-workspace files were not overwritten. No commit, merge or push
was performed by this task. The first format-only validation results follow;
the later Python/CI integration results are recorded below.

## Environment and commands

Ubuntu WSL on the development PC; Rust 1.100.1 (`20ddd0171`, 2026-11-25), rustfmt,
clippy and the `aarch64-linux-android` standard-library target installed using the
official minimal rustup installer. PATH/profile files were not changed. The host
checks used `CARGO_TARGET_DIR=/tmp/koffient-format-target`.

```sh
cargo fmt --manifest-path native/Cargo.toml -p koffient-format -p koffient-cli -p koffient-layout --check
cargo test --manifest-path native/Cargo.toml -p koffient-format -p koffient-cli -p koffient-layout
cargo clippy --manifest-path native/Cargo.toml -p koffient-format -p koffient-cli -p koffient-layout --all-targets -- -D warnings
cargo build --manifest-path native/Cargo.toml --release -p koffient-cli
```

Result: 26 tests passed (8 existing format tests, 16 new streaming/GGUF tests,
2 existing layout tests), zero failures; clippy passed with warnings denied.
Rust Core tests/builds are a separate integration task and are not counted here.

New cases cover explicit wire types and backend mismatch, version gating, exact
payload round trip, corruption in the final CRC chunk, truncated files, overflowing
ranges, duplicate/overlapping sections, unknown critical sections/flags, directory
and manifest allocation bounds, EOF confinement, rejected invalid GGUF headers,
output preservation, bounded 64 KiB reads and cooperative cancellation.

## Real GGUF round trip

Ran `native/tests/test_gguf_cli.py` with the actual
`granite-4.0-350m-q4_k_m.gguf`, 236,985,728 bytes. This is a model payload, not an
importance-matrix file or a synthetic header fixture. Packaging, inspect, validate,
extract and SHA256 comparison passed. The source file remained unchanged.

- Payload SHA256: `f8ff938f78548718db1c37959c7aad7209858552043184c4721b9921bebdea1a`.
- Container overhead: 4096 bytes.
- Overwrite attempts against the existing output and original input were rejected.
- Invalid-format packaging removed its incomplete output.
- A flipped final payload byte caused checksum validation failure.

The temporary test artifacts were cleaned by the test. `/usr/bin/time -v` reported
maximum RSS 21,504 KiB for the complete Python-driven test process tree. This includes
Python and is not an Android inference measurement.

## Primary model artifact retained for runtime integration

Artifact: `C:/koffient-work/format-gguf-artifacts/granite-4.0-1b-q4_0.koff`.
Integrity record: adjacent `granite-4.0-1b-q4_0.integrity.json`.

| Field | Verified value |
|---|---|
| Container version | KOFF 0.3 |
| Format/backend | GGUF (2) / llama.cpp (2) |
| Container size | 922,003,584 bytes |
| Payload offset / length | 4096 / 921,999,488 bytes |
| Container SHA256 | `954d3daf9f45419b87c904575d66461d13622c5590d61d09a792eff9ecf28547` |
| Payload SHA256 | `0e0bedea8378b70def3922970ff02dda68ae91ee2bd4154a31235963ed94768c` |
| Source | `granite-4.0-1b-q4_0-emb-q4_0-imat-ffn_down-q4_0.gguf` |

The payload digest matches the selected model card. The source GGUF is unchanged.
`/usr/bin/time -v koff pack-gguf ...` reported maximum RSS 2048 KiB and wall time
21.21 seconds, including writing and validating the 922 MB file on the Windows
volume mounted in WSL. This is a host packaging result; it demonstrates that the
packer does not hold a model-sized heap copy. It is not a phone latency claim.

## ONNX compatibility

Ran the unchanged `native/tests/test_topology_integration.py` against the new CLI
with the isolated Python environment recorded in `native/tests/requirements-onnx.txt`.
Both original and topological external-weight layouts were packed, validated,
extracted, loaded by standard ONNX tooling and executed by its reference evaluator.
The physical weight order differed and inference outputs matched. Result: PASS.
Saved output: `C:/koffient-work/format-gguf-artifacts/onnx-smoke.log`.

## Main-workspace Python preparation and CI checks

After import, `cargo fmt --all -- --check`, `cargo test --locked --workspace
--all-targets` and `cargo clippy --locked --workspace --all-targets -- -D warnings`
passed in the primary workspace. Total: 31 Rust tests, including 5 Core lifecycle
tests. The ONNX integration above passed again against the primary-workspace CLI.

The initial `KOFF_BIN=<compiled Rust CLI> python -m pytest tooling/tests -q` passed
94 tests on WSL Python **3.14.4**, including 19 new preparation tests. These reject unknown source/hash,
wrong revision/hash expectations, size/hash mismatch, path escape and unsupported
format; exercise a real Rust packing round trip and extraction; reject a source
changed during packing; and preserve another writer's output during a publication
race. Local JUnit report: `C:/koffient-work/ci-verify/python-results.xml`.

Ran the standalone wrapper with the existing real Qwen release package,
`--expect-source hf:Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`
and the expected payload SHA. Source/package metadata and licence were read;
no new conversion or quantization was performed. The wrapper completed with
streaming Rust validation and an independently matching embedded payload hash.

| Field | Verified value |
|---|---|
| Output | `C:/koffient-work/format-gguf-artifacts/qwen3-0.6b-from-package.koff` |
| Sidecars | adjacent `.koff.provenance.json` and `.koff.LICENSE` |
| Container bytes / SHA256 | 396,709,152 / `7ab7e67920619f0ea8cc46411f5c304ef625a3c5d756ca07841e3bc80e70b85d` |
| Payload bytes / offset | 396,705,056 / 4096 |
| Source and embedded payload SHA256 | `7771b2cc9e84b173ad853efc499a822e115a3d3f288b552307f5e9dcac31cb41` |
| Licence | Apache-2.0, text preserved from package |
| Licence SHA256 | `832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e` |
| Layout / additional quantization | original GGUF / none |

`/usr/bin/time -v` reported max RSS 21,248 KiB, wall time 59.02 seconds for the
complete Python→Rust preparation on WSL/Windows storage, including multiple
integrity passes. This is a host packaging result, not phone inference performance.
Time log: `C:/koffient-work/ci-verify/qwen-package-time.txt`.

`.github/workflows/verify.yml` passed actionlint 1.7.12 (shellcheck not installed,
so `-shellcheck=` was supplied). The actionlint release archive SHA256 was checked
against its published checksum before execution. The workflow pins action SHAs,
llama.cpp b12199, Rust/Python and Android tool versions; runs Rust/Python/ONNX,
host C++ policy tests, KMP/Android tests, AAR/APK assembly and Android lint. No
remote workflow run or publish was performed. Android build/test/lint validation
is coordinated by the application integration task, not duplicated here.

## Final metadata and Python 3.11 verification

CI now pins **Python 3.11.9**. NumPy was changed from 2.5.5 (requires Python >=3.12)
to 2.4.6; remaining ONNX pins are unchanged. An isolated Linux Python 3.11.9
environment passed all 94 tests and ONNX original/topology parity before metadata
changes, then passed all **100 tests** after metadata/layout-provenance support.
An isolated Windows Python 3.11.9 environment passed 91 tests with 3 Linux-Rust
integration cases skipped before the last 6 provenance cases were added.
The original Windows workspace interpreter is also 3.11.9. The initial 3.14 result
above is preserved as a separate observation, not relabelled as a 3.11 run.
ONNX integration here uses the ONNX reference evaluator, not an Android ONNX Runtime adapter.

Final Rust workspace: **37 tests** (5 Core, 8 existing format, 16 streaming,
6 metadata, 2 layout), fmt and clippy with warnings denied passed. The Android
`aarch64-linux-android` release Core staticlib also built with the new locked
serde/serde_json/sha2 dependencies. Metadata tests cover invalid JSON/UTF-8/depth/
node count/size, duplicated fields, source/revision/licence/backend/tokenizer
semantics, incorrect declared SHA, CRC corruption and payload mutation with a
repaired CRC. The independent SHA still rejects the mutated payload.

Ruff 0.17.7 correctness checks (`E9,F63,F7,F82`) passed for tooling/native scripts;
the same check is in CI. Actionlint passed after the final workflow changes.
All pinned action commits were independently resolved using `git ls-remote`
against their official repositories, not inferred from actionlint:

| Action/tag | Verified commit |
|---|---|
| actions/checkout v4 | `11d5960a326750d5838078e36cf38b85af677262` |
| actions/setup-python v5 | `a26af69be951a213d495a4c3e4e4022e16d87065` |
| actions/setup-java v4 | `cf277c60eb25467037889841efdb72551f06f6c3` |
| actions/upload-artifact v4 | `ea165f8d65b6e75b540449e92b4886f43607fa02` |
| android-actions/setup-android v3 | `9fc6c4e9069bf8d3d10b2204b1fb8f6ef7065407` |

Saved evidence: `C:/koffient-work/ci-verify/action-refs.json`,
`python311-results.xml`, `python311-metadata-results.xml`, `python311-final-results.xml`.

Selected Granite was first packaged with the original no-metadata writer as
`granite-4.0-1b-from-package.koff` plus provenance/LICENSE. Source was a new
`model package` result for the selected Q4_0 recipe, not the older Q4_K_M release.
The container hash matched the earlier artifact (`954d3daf…`), payload SHA matched
`0e0bedea…`; host wrapper max RSS was 21,504 KiB and wall time 149.61 s.

New artifacts containing optional section 5 were then created under distinct names
in `C:/koffient-work/format-gguf-artifacts/`; all earlier artifacts were retained:

| Artifact | Container SHA256 | Bytes | Host max RSS / elapsed |
|---|---|---:|---|
| `granite-4.0-1b-with-metadata.koff` | `67625dd17bd9547c26bedf132d0cad64f5ae3bf5552341ff46356aebf65534fb` | 922,003,584 | 19,200 KiB / 90.21 s |
| `qwen3-0.6b-with-metadata.koff` | `2930a17e0f36816e3a6baadbb079db53ce2278e0cc504a81e5cd203a0af29a9e` | 396,709,152 | 19,456 KiB / 41.19 s |

Both have adjacent `.koff.provenance.json` and `.koff.LICENSE`, unchanged input
payload hashes, offset 4096 and original GGUF layout. The metadata fits into the
pre-payload alignment padding, so these two file sizes did not grow. This is not
a general promise that metadata will always fit into 4096 bytes.

The new CLI validated both files and printed embedded metadata. A saved actual
pre-extension CLI independently accepted the new Granite file, confirming old
reader compatibility with noncritical section 5. Output:
`C:/koffient-work/ci-verify/old-reader-metadata-compatibility.txt`.
The final packer wrapper can also preserve a registered upstream layout policy
and hashes; this support alone is not proof of a real GGUF topology transformation.

## Limits

These checks establish container compatibility, bounded-memory handling, byte
preservation and ONNX topology behavior. They do not establish GGUF inference
correctness through the new Rust/KMP path, Android memory/latency, or completion of
the entire MVP. Those require the separate native bridge and physical phone tests.
