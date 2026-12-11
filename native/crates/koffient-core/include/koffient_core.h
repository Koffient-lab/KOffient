#ifndef KOFFIENT_CORE_H
#define KOFFIENT_CORE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Handles are registry IDs, never pointers; a stale/closed ID fails safely.
 * All result/event bytes are borrowed for the duration of their callback.
 * Backend ownership transfers to create ONLY when its return value is nonzero.
 * load/run/unload/prepare are exclusive; cancel is concurrent, close returns BUSY
 * until an active operation returns. Never unwind exceptions across this ABI.
 */
enum { KOFF_OK=0, KOFF_INVALID=1, KOFF_BUSY=2, KOFF_CANCELLED=3, KOFF_BACKEND=4 };
enum { KOFF_WARMUP=1, KOFF_CHAT=2 };
typedef void (*KoffWrite)(void *user, const uint8_t *bytes, size_t length);
typedef void (*KoffProgress)(void *user, uint32_t done, uint32_t total);
typedef struct {
    KoffProgress progress;
    KoffWrite delta;
    void *user;
} KoffEvents;
typedef struct {
    uint32_t n_ctx, n_threads, kv_q8, reserved;
    uint64_t cpu_mask;
} KoffLoadOptions;
typedef struct {
    uint32_t abi_version;
    void *user;
    /* fd is borrowed, seekable, open until unload/destroy. Duplicate it before
     * fdopen/fclose. payload is at offset; physical EOF is offset+length.
     * path is metadata for cache identity only: load from fd, not a reopened path.
     * Nonzero return MUST report a JSON error through the sink.
     */
    int32_t (*load)(void *user, int64_t fd, uint64_t offset, uint64_t length,
        const uint8_t *path, size_t path_len, const KoffLoadOptions *options,
        KoffWrite sink, void *sink_user);
    /* request is UTF8 JSON. WARMUP: system,tools,thinking,cache_dir;
     * CHAT: messages,tools,thinking,max_tokens. tools/messages are JSON values.
     * Same parsed result/metrics JSON as Lab; callbacks stream progress/deltas.
     */
    int32_t (*run)(void *user, uint32_t operation, const uint8_t *request,
        size_t request_len, const KoffEvents *events, KoffWrite sink, void *sink_user);
    void (*prepare)(void *user);
    void (*cancel)(void *user);
    void (*unload)(void *user);
    void (*destroy)(void *user);
} KoffBackend;

uint64_t koff_core_create(const KoffBackend *backend);
int32_t koff_core_prepare(uint64_t handle);
int32_t koff_core_load(uint64_t handle, const uint8_t *path, size_t path_len,
    const KoffLoadOptions *options, KoffWrite sink, void *sink_user);
int32_t koff_core_run(uint64_t handle, uint32_t operation,
    const uint8_t *request, size_t request_len, const KoffEvents *events,
    KoffWrite sink, void *sink_user);
int32_t koff_core_cancel(uint64_t handle);
int32_t koff_core_unload(uint64_t handle);
int32_t koff_core_close(uint64_t handle);

#ifdef __cplusplus
}
#endif
#endif
