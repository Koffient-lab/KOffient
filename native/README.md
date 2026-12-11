# Native KOFF format and integration

The format/layout/CLI originate from `origin/koffient-format` commit `286fc14`.
The GGUF extension preserves ONNX and adds streaming KOFF 0.3 validation/packing.
See [the wire specification](../docs/koff-format.md) and [ADR](../docs/adr/0001-gguf-container.md).
For the complete existing Python preparation pipeline and verified GGUF package
conversion with source/license/SHA provenance, see
[preparation to KOFF](../docs/preparation-to-koff.md).

## Build and checks

Rust/Cargo are required; this integration was developed with Rust 1.100.1 in Ubuntu
WSL. Format metadata uses serde/serde_json and SHA256 uses sha2; exact dependency
versions are recorded in Cargo.lock. Use `--locked` for reproducible builds.

```sh
cd native
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p koffient-cli
```

Keep the build target outside a OneDrive source tree if necessary:
`CARGO_TARGET_DIR=/tmp/koffient-format-target cargo test --workspace`.

For ONNX topology integration, install `pip install -r tests/requirements-onnx.txt`
in an isolated Python environment and run
`python tests/test_topology_integration.py --koff-bin target/release/koff`.

## GGUF package

```sh
target/release/koff pack-gguf /models/model.gguf /models/model.koff model-name
target/release/koff inspect /models/model.koff
target/release/koff validate /models/model.koff
# Optional export, streamed and refused if the destination already exists:
target/release/koff extract /models/model.koff /models/restored.gguf
python3 tests/test_gguf_cli.py --koff-bin target/release/koff --model /models/model.gguf
```

`pack-gguf` creates a new file, refuses overwrites and preserves every GGUF byte.
`inspect` and `validate` use the streaming reader; neither allocates a model-sized
buffer. Successful validation proves container structure/CRC, not model quality
or backend compatibility. The test compares extracted payload SHA256, exercises
corruption and overwrite rejection, and preserves the supplied source model.

The original `pack`, `pack-external`, `topo-plan`, `topo-export` and ONNX extraction
commands remain available. Native execution and the Kotlin API are separate
integration components; container support alone is not the complete SDK.

## CRC integrity checks on ARM64

The streaming reader checks every section on every load. On ARM64 it selects
the IEEE CRC32 instructions only after runtime feature detection; other CPUs
keep the software implementation. This does not change the checksum, format,
64 KiB read bound or cancellation granularity. Metadata SHA256 remains checked.
The implementation uses Rust's documented [CRC32 intrinsic](https://doc.rust-lang.org/core/arch/aarch64/fn.__crc32d.html)
and [runtime feature detection](https://doc.rust-lang.org/std/arch/macro.is_aarch64_feature_detected.html).

Unit tests compare CRC with an independent bitwise implementation across word,
stream, unaligned-slice and incremental-update boundaries. For an actual Android
CPU check, build the test-only static example and link its C launcher with NDK:

```sh
cargo build --locked -p koffient-format --example crc_probe --release --target aarch64-linux-android
# Use the NDK's aarch64-linux-android31-clang for the host OS:
aarch64-linux-android31-clang tests/crc_probe_main.c \
  target/aarch64-linux-android/release/examples/libcrc_probe.a -ldl -lm -o crc-probe
```

The probe compares the production `crc32` function with 114 independent known
and generated cases. On the OnePlus 9R it returned
`CRC32 IEEE probe: PASS (ARM hardware, code=2)` on 11 December 2026.
Its test entry point is not included in the production Core/JNI ABI.
