# Native host acceptance — 2026-12-11

Scope: Linux x86_64 CPU probes using llama.cpp b12199, commit
`372dc5ca157276beb6c67b2e92477e8d662e964a`. GPU backends were disabled. This record verifies native
state handling, file identity, SDK/Core integration and the selected Granite preparation pipeline.
Android lifecycle, ARM execution and phone performance have separate device evidence; host timings
must not be substituted for them. The production C++ was kept frozen during final phone QA.

## Native state and Core

Policy tests passed for sticky history boundaries, rejected rollback, damaged checkpoints, UTF-8
result serialization and CPU capacity limits. Real Granite and Qwen CPU probes exercised prefix
restoration, graph cancellation, cache repair, history trimming and recent-conversation restoration.
The Qwen f16 prefix was 138,104,404 bytes, confirming that the previous 128 MiB limit was insufficient.
The prefix budget is now 192 MiB, the single recent snapshot 256 MiB, and the total native cache
budget 512 MiB including the temporary save. Snapshots stream through files without a full KV RAM copy.

The final SDK JNI → Rust Core → validated descriptor → llama.cpp CPU smoke passed on both raw
Granite GGUF and the final reordered KOFF. It checked actual load, warmup and generation; callback
cancellation; busy/stale handle rejection; singleton ownership; invalid inputs; cleanup after an early
cancelled replacement; and descriptor counts after close. The KOFF backend log records payload
offset **8192**, length **921,999,488 bytes**. The first 1222 prompt tokens were reused in chat.
The cancelled graph retained 1237 verified KV tokens. These are functional probes, not quality scores.

`core_backend_smoke --edge-only` also verifies incomplete UTF-8 in the final structured result and
the distinction between the inactivity clock, explicit cancellation and the overall 15-minute limit.
The adapter still supports one live runtime per process; a second creation is rejected explicitly.

Evidence lives under `C:/koffient-work/native-smoke-tools/`, including
`topology-final-core-result.json`, `topology-final-core.log`, the `p1-*-result.json` results and
`core-{granite,qwen}-result.json`. Historical outputs are identified separately from current binaries
in the hash manifest; they do not imply that an older result was produced by a later rebuilt binary.

## Final physical layout and artifact

The final capture contains **1900 dependency DAG nodes / 362 weights**, from a **Linux x86_64 host
CPU** with the pinned backend. The earlier exploratory count of 1771 referred only to scheduled
callback nodes. This is not an Android ARM graph. ARM packing nodes and allocations can differ.

The existing Rust topological first-use planner generated the physical placement. All 362 tensor
positions changed. Directory entries and physical blocks move together, as required by the backend;
per-tensor quantized bytes, descriptors and GGUF key/value metadata remain identical. Fresh staged
capture must match the complete planned capture, including operations and dependencies. A forged
self-attested reusable trace is rejected.

Before publication, the mandatory CPU parity probe compared **9,633,792 float logits bit for bit
over 96 steps / three fixed fixtures**, including identical greedy token IDs. Its report binds both
input SHA-256 values before and after the probe, the full backend revision and parity executable hash.
The transform report and build record bind the parity report hash. All raw evidence and a serializable
build record are prepared before publication; ordinary evidence/link/append failures roll back both
owned links. The shared `builds.jsonl` append API does not provide power-loss transaction guarantees.

The final file is
`C:/koffient-work/format-gguf-artifacts/layout/granite-4.0-1b-topology-v1-release.koff`.
It is **922,007,680 bytes**, with GGUF payload at **8192**. Metadata records the layout, host scope,
report/parity references and explicit absence of measurements on this new payload SHA. Parent CPU
quality references use label `acceptance-20261211-q4-kq8`; parent scores are not copied as new results.

| Artifact | SHA-256 |
| --- | --- |
| Original GGUF | `0e0bedea8378b70def3922970ff02dda68ae91ee2bd4154a31235963ed94768c` |
| Reordered GGUF payload | `7060e2b383afb10a4d3d99879799b078d3d6f15df6a5a5073f4aa315187a1d56` |
| Final KOFF | `b2039015f31073eb7681aa1c0f94d3a509fc887a88f3fcc98c28305708be97cc` |
| Layout report | `d5f3c39698b2f93c48ae8cbb21fa4fbf29a111f30818068e94110ca98b645538` |
| Bound parity report | `7bbf666c49497a7dc48ebc2339c01d7668cc5b4649748b8251ad6133bc34c0ce` |
| Trace executable | `039f5f224698e8b21aefe93b426354ef6b09529ae5e1fe7ef08cd9efb783d966` |
| Parity executable | `a514a5db820555b97b873a318ae506d428ab3679dba977a008aa2aa9d69e3df7` |
| Rust planner executable | `bc6883fe9995ed18a8d6a71d358e0b10b1f878898eef9f611161a068bee28fc0` |
| Placement plan | `047e8561aa8dc3324cfee06bf324b9cb500664f8254d00858c7935b56ac6118a` |

Transform build ID:
`20261211T062008Z-transform-granite-4.0-1b-q4_0-emb-q4_0-imat-ffn_down-q4_0-topology-v1`.
Its directory under `C:/koffient-work/results/raw/builds/` contains the exact trace/parity executables,
source snapshots, source and staged traces, placement plan, bound parity report and host environment.
The full probe/source/output hash inventory is
`C:/koffient-work/results/app-acceptance-2026-12-11/native-probes-final-manifest.json`.

The topology tests passed **34 cases with the real Rust planner**; the full Python suite passed
**138 tests**. Numerical equivalence over these fixtures is not a broad language-quality evaluation.
Physical layout does not itself establish a speed benefit: the backend can copy/repack weights into
its own RAM buffers. The earlier failed `03934…` GGUF and intermediate `f7e2…` KOFF are not release
artifacts.

## Checkpoint hash/fsync profiling, without production changes

Read-only review confirms two complete validations on the first useful recent restore after a model
load: `inspect_recent()` validates before using the saved history boundary, then
`restore_recent_if_better()` validates again before loading state. `recent_checked` prevents the first
inspection from recurring on every chat in the same model lifetime. A mismatched model identity is
currently rejected after the first hash. The `restored in … ms` log starts after both validations,
so it does not represent their combined latency.

An external host profiler used a real **76,664,388-byte state payload**, the production 64 KiB
`hash_file` helper and the same trailer format. It streamed a disposable copy, measured hash,
trailer flush and fsync separately, then performed both complete validation reads. All six resulting
checkpoints validated; only the profiler's temporary files were removed. The source checkpoint and
production source were unchanged.

| Filesystem, three runs | Hash | fsync | First complete verify | Second complete verify |
| --- | ---: | ---: | ---: | ---: |
| WSL Linux ext4 | 57.7–58.2 ms | 42.9–69.0 ms | 59.4–59.9 ms | 57.8–58.8 ms |
| Windows volume through `/mnt/c` | 441–986 ms | 23.9–38.7 ms | 449–766 ms | 480–2060 ms |

The second scan is measurable, and read latency depends strongly on the host filesystem bridge.
These numbers do **not** explain the phone's previously observed ~7.4-second combined checksum/fsync
tail. Separate measurements on the app UID are needed to attribute that Android delay. The current
foreground-service protection remains necessary until save and unload return.

Evidence: `checkpoint-profile.cpp`, `profile-checkpoint.sh`, `checkpoint-profile-ext4.json` and
`checkpoint-profile-windows.json` in `C:/koffient-work/native-smoke-tools/`; their hashes and the probe
binary hash are in the manifest. No validation was removed. Any future optimization must preserve
validation before using the saved history boundary and address path replacement/immutable-descriptor
ownership. Removing the second hash alone would not resolve the existing path-open TOCTOU boundary.

## Candidate 6: avoid a nearly duplicate large-prefix recent write

Final stock-six-tools device QA on candidate 5 found a real inefficiency: a 1233-token fixed
prefix occupied 77,354,564 bytes, then a short 2+2 conversation produced a 1253-token recent file
of 78,609,284 bytes. Saving recent took 7849 ms (149 ms write, 7695 ms combined checksum/fsync),
and native unload took 8245 ms. This result motivated a bounded cache-write policy change; it is
not inferred from the host profiler above.

Candidate 6 skips recent only when all of these conditions hold:

- The already saved/fully verified fixed-prefix file is at least 32 MiB.
- Its receipt still matches model/config identity, path, token count, device/inode, size and
  nanosecond modification/change timestamps. No additional full checksum is added to unload.
- Live cached tokens begin with that exact prefix, with only 1–128 additional tokens.
- No trimmed history window needs preservation.

The bound is one existing 128-token prefill batch. The 32 MiB gate preserves the useful small
recent snapshots of the plain-chat profile. A missing or changed prefix causes the old save
behavior. Successfully skipping removes an older disposable recent; Kotlin chat history remains
untouched and supplies the short tail after resume. Full integrity checks of every loaded state
remain in place. Cache version/identity was not changed, so existing fixed-prefix files are reused.

The migration path may discard an old redundant recent after bounded footer/header/prefix-token
peeks. The complete prefix token sequence must match: identity/count alone cannot establish that
the same tools/system prompt were used. Unverified hints never select a history window or enter
the loader. A failed deletion falls back to the existing validated path.

The first real Granite CPU probe passed with prefix **1233 / 77,354,564 bytes**, short tail **25**,
no recent write, and unchanged prefix receipt. Resume reused **1233** tokens, computed **48** new
tokens and returned the earlier code **ORION**. Missing-prefix fallback saved recent. A long
**1430-token / 89,713,556-byte** recent was saved and restored with identical native KV bytes.
Policy boundary/identity/mutation tests and Core UTF-8/deadline edge tests passed. The expanded
probe also passed: a plain-chat **43-token prefix + 95-token tail** retained its useful
**8,658,644-byte** recent snapshot. A fresh complete SDK JNI → Rust Core smoke passed with both
the raw selected GGUF and unchanged final topology KOFF, including cancellation and ownership checks.
Phone timings for candidate 6 are separate device evidence, not inferred from these host results.

New evidence uses the `candidate6-*` filenames in `C:/koffient-work/native-smoke-tools/`.
The principal results are `candidate6-recent-policy-expanded-result.json` and
`candidate6-core-result.json`; the separate hash inventory is
`C:/koffient-work/results/app-acceptance-2026-12-11/candidate6-native-probes-manifest.json`.
The preceding topology/quality proof files and `native-probes-final-manifest.json` remain historical
and unchanged; new native probe hashes are not substituted into those earlier records.

A test-only revision passed the same real-model fixture with additional receipt checks: a repeated
warmup used live memory and refreshed its receipt after `utime`; the missing-prefix and modified-prefix
fallbacks both had an asserted **50-token** tail. A same-size prefix mutation with an explicitly
different timestamp invalidated its receipt, saved recent, then failed full integrity validation on
reload. Warmup recomputed and repaired the prefix; the resumed history still returned **ORION**.
Production source, APK and AAR were checked byte-for-byte against the preceding inventory and were
unchanged. Evidence is `candidate6-recent-policy-r2-result.json` and the separate
`candidate6-native-probes-manifest-r2.json` (SHA-256
`80a63146a55f9e86f408ef80241324c47b0250853be5ecd9bcf1f4a74d170d2a`).

## Candidate 7: retain a verified recent ancestor for short continuations

Candidate 6 device QA confirmed another duplicate write: a restored 1485-token recent of
93,164,036 bytes was replaced by a 1509-token file of 94,669,700 bytes after only 24 additional
tokens. That save took 5128 ms and unload took 5494 ms. This is separate from the fixed-prefix
case addressed above.

The fixed-prefix skip still takes priority. Otherwise candidate 7 retains a recent file of at least
32 MiB when its successful-save or fully validated restore receipt is unchanged, every ancestor
token matches the live state, model/config identity matches, and all three history-window fields
match. The cumulative tail from that durable ancestor must be **0–128 tokens**, including a dirty
state with identical tokens. Shrinking, another branch, changed/missing files, changed windows or
more than 128 additional tokens use the existing save behavior. Retention does not touch file
contents or timestamps; the next load still performs the existing complete integrity validations.
Only token IDs and small metadata are retained in memory, with no second tensor-state copy.

The real CPU probe passed with a **1484-token / 93,101,300-byte** ancestor. A dirty zero-token tail
and cumulative tails of **23** and **40** kept the file's fingerprint, size, inode and nanosecond
modification/change timestamps unchanged. Resume used **1484 cached + 38 new tokens** and returned
**ORION**. At a cumulative **203-token** tail, a valid **1687-token / 105,836,708-byte** checkpoint
replaced the old ancestor. These are host observations; device measurements remain separate.
Evidence: `candidate7-recent-ancestor-result.json`, its log and `candidate7-policy-tests.log` in
`C:/koffient-work/native-smoke-tools/`. Earlier strict-size and truncated-response fixture attempts
are preserved as unsuccessful fixture logs and are not acceptance evidence.

The complete candidate 6 revision-2 prefix regression also passed on candidate 7, including
missing/modified prefix fallback, receipt refresh, exact long KV restoration and the useful small
plain-chat snapshot. The full SDK JNI → Rust Core smoke passed with raw GGUF and final topology
KOFF. `candidate7-native-probes-manifest.json` binds those results and archived probe binaries to
APK `d82a4f6cdafe4a195122982413eaec28eeda58889eb65015ee4317e20aee9f4d` and AAR
`fe7f808afbcf39b0cc090679c3a72f49e385c77de3ad694e3bbd86361e4f57c1`; the embedded ARM64 native
libraries match between APK and AAR. Manifest SHA-256:
`1c943106908514ecf966b65fdbe66df3732309801a100cb3917c5880b491ced4`.
Candidate 6, its test revision and the topology proof retain their separate historical inventories.

A focused test-only revision then distinguished cumulative policy from a last-message threshold:
after the 40-token tail, two separate **63-token** continuations each crossed an unload/load boundary.
At cumulative **103**, the 1484-token ancestor remained unchanged; at cumulative **166**, it was
replaced by a valid **1650-token / 103,515,476-byte** checkpoint. Both restores reused **1484** cached
tokens, with bounded prefill of **101** and **164** tokens. Each successful retention/save reset the
dirty flag, ruling out an unchanged file caused by a failed write. Production source, APK and AAR
were rechecked unchanged. The earlier 203-token single-step result remains historical; the separate
`candidate7-recent-ancestor-r2-result.json` supplies the cumulative short-step proof.
Its separate inventory is `candidate7-native-probes-manifest-r2.json`, SHA-256
`5a427ba01c2b832007990844506116e05411cbf32ae9c5054debb5a9aee04d05`, linked to the unchanged
preceding `1c9431…` manifest rather than replacing it.
