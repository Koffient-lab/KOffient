Read-only review. Do not edit files or execute commands; use Read/Glob/Grep only. Do not read phone screenshots,
private histories or unrelated files. Return concrete findings in Russian with file:line references, separating
proven bugs from hypotheses. If no actionable bug is found, say so without inventing minor findings.

Review the new short-tail recent-checkpoint policy in apps/lab-android/app/src/main/cpp/lab_jni.cpp,
cache_policy.h, checkpoint_file.h and corresponding tests under app/src/test/cpp.

Measured trigger on OnePlus 9R: the default six tools produce a fixed prefix of 1233 tokens / 77.35 MB.
After a very short chat, the old policy saved a recent checkpoint of 1253 tokens / 78.61 MB, taking 7.85 s
to save and 8.25 s to unload. Almost the entire fixed prefix was duplicated to avoid recomputing 20 tokens.

The new policy should skip that redundant large recent save only when a matching fixed prefix checkpoint has
already been saved or integrity-verified in the current load, its file identity/stat receipt remains valid,
and the live cached sequence extends that exact prefix by a small number of tokens. A small fixed prefix
should retain useful recent caching. Long conversations should continue to save/reuse recent. An absent,
changed or unverifiable prefix must fall back safely. Old recent state must not cause wrong-context reuse.
User history remains persisted by Kotlin independently of disposable native caches.

Focus on receipt lifetime, reset on model/config/prefix changes, descriptor/path identity, stale recent behavior,
failure/cancellation cleanup, hidden full-file I/O during unload, and reconstructing the conversation after
resume. The checksum on actual restore must remain; this change must not turn stat timestamps into a substitute
for validating a file before reading it into the runtime. Check that the real-model and policy tests establish
the claimed behavior, including the small-prefix and missing/modified-prefix fallback cases.

Also inspect the migration prefilter before inspect_recent: a trailer/header/prefix peek may be used only
to delete a disposable redundant old checkpoint, never to accept state or apply unverified history-window
metadata. Check bounded reads, agreement between counts, exact prefix matching and preservation of useful
long snapshots. Actual restored files must still pass the original full checksum validation.
