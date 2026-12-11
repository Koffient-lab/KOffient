Read-only review using Read/Glob/Grep only. Do not edit or execute commands. Do not read phone screenshots,
private histories or unrelated files. Reply in Russian with concrete findings and file:line references;
separate production bugs, test gaps and hypotheses. Do not invent findings if the implementation is sound.

Review the candidate7 durable recent-ancestor retention in apps/lab-android/app/src/main/cpp/lab_jni.cpp,
cache_policy.h, checkpoint_file.h and corresponding tests under app/src/test/cpp.

The preceding fixed-prefix optimization passed actual phone tests: stock six tools form a durable 1233-token
77.35 MB prefix; short tails of 20/43/20 tokens now skip redundant recent writes and unload in 271/315/272 ms instead of
8.25 s. It applies only to a fully verified unchanged prefix >=32 MiB, exact tokens and untrimmed history.

The next phone test exposed the same issue for long conversations. A verified recent of 1485 tokens / 93.16 MB
was restored successfully. After just 24 new tokens, unload rewrote 1509 tokens / 94.67 MB, taking 5.49 s. Candidate7
retains the existing durable recent as an ancestor while the cumulative tail is 1–128 tokens. A later longer
tail still writes a new checkpoint. Kotlin persists complete messages independently of native caches.

Check receipt lifetime across load/save/unload/cancel, stat capture after our LRU touch, exact model/config,
token ancestor and all history-window fields, cumulative delta from the saved checkpoint, stale or missing
file fallback and precedence of fixed-prefix skip. Retention should not rewrite or touch the old file, add
a full-file hash on unload or create a model-sized buffer. A new successful save must update metadata,
tokens and receipt consistently. Actual restore must still perform full integrity validation.

Check the real-model evidence and tests: long recent -> short continuation -> unchanged disk file -> resume
using ancestor plus tail; cumulative tail>128 causes replacement; missing/changed receipt and different
branch/window do not retain; small recent behavior remains unchanged. Earlier review test gaps for memory
warmup receipt refresh, corrupted-prefix fallback and the small-prefix exception have already been covered
by candidate6-r2 tests. Focus on the new ancestor path and any regressions introduced by it.
