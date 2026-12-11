#pragma once

// Included by lab_jni.cpp after the engine implementation. The SDK JNI entry points enter Rust
// first; Rust validates/open-owns the model and calls this adapter through its registered table.
#include "koffient_core.h"
#include <limits>
#include <memory>

namespace {

struct CoreBackendOwner {
    FILE * model_file = nullptr; // owns only dup(fd), never Core's descriptor
};

int32_t backend_error(KoffWrite sink, void * user, const char * message) noexcept {
    if (!sink) return KOFF_BACKEND;
    try {
        const auto output = error_json(message);
        sink(user, reinterpret_cast<const uint8_t *>(output.data()), output.size());
    } catch (...) {
        static constexpr char fallback[] = "{\"ok\":false,\"error\":\"native backend failure\"}";
        if (sink) sink(user, reinterpret_cast<const uint8_t *>(fallback), sizeof fallback - 1);
    }
    return KOFF_BACKEND;
}

int32_t backend_result(const std::string & result, KoffWrite sink, void * user) {
    const auto parsed = common_json::parse(result);
    sink(user, reinterpret_cast<const uint8_t *>(result.data()), result.size());
    if (parsed.value("ok", false)) return KOFF_OK;
    return parsed.value("error", "") == "cancelled" ? KOFF_CANCELLED : KOFF_BACKEND;
}

void core_backend_unload(void * user) noexcept {
    auto & owner = *static_cast<CoreBackendOwner *>(user);
    try { unload_model(); }
    catch (...) { free_all(); purge_allocator(); }
    if (owner.model_file) { fclose(owner.model_file); owner.model_file = nullptr; }
}

int32_t core_backend_load(void * user, int64_t descriptor, uint64_t offset, uint64_t length,
                         const uint8_t * path_bytes, size_t path_len, const KoffLoadOptions * options,
                         KoffWrite sink, void * sink_user) noexcept {
    auto & owner = *static_cast<CoreBackendOwner *>(user);
    FILE * file = nullptr;
    try {
        if (!sink || !options || !path_bytes || descriptor < 0 || descriptor > std::numeric_limits<int>::max())
            return backend_error(sink, sink_user, "invalid backend load arguments");
        struct stat info {};
        if (fstat(static_cast<int>(descriptor), &info) != 0 || info.st_size < 0 || length == 0 ||
            offset > static_cast<uint64_t>(info.st_size) || length != static_cast<uint64_t>(info.st_size) - offset)
            return backend_error(sink, sink_user, "GGUF payload bounds changed after validation");
        const int duplicate = dup(static_cast<int>(descriptor));
        if (duplicate < 0) return backend_error(sink, sink_user, "cannot duplicate model descriptor");
        file = fdopen(duplicate, "rb");
        if (!file) { close(duplicate); return backend_error(sink, sink_user, "cannot open model stream"); }
        if (fseeko(file, static_cast<off_t>(offset), SEEK_SET) != 0) {
            fclose(file);
            return backend_error(sink, sink_user, "cannot seek to GGUF payload");
        }
        LOGI("Core model source: %s, payload offset %llu, length %llu bytes, validated fd",
            offset == 0 ? "GGUF" : "KOFF/GGUF",
            static_cast<unsigned long long>(offset), static_cast<unsigned long long>(length));
        const std::string path(reinterpret_cast<const char *>(path_bytes), path_len);
        const auto output = load_model(path, options->n_ctx, options->n_threads, options->kv_q8 != 0, options->cpu_mask, file);
        const bool ok = common_json::parse(output).value("ok", false);
        if (ok) {
            // Same physical file but a different payload range must not share a native state cache.
            const uint64_t range[] = {offset, length};
            g.model_identity = lab::hash_bytes(range, sizeof range, g.model_identity);
            owner.model_file = file;
            file = nullptr;
        } else {
            free_all();
            purge_allocator();
        }
        if (file) { fclose(file); file = nullptr; }
        return backend_result(output, sink, sink_user);
    } catch (const std::exception & e) {
        free_all();
        if (file) fclose(file);
        return backend_error(sink, sink_user, e.what());
    } catch (...) {
        free_all();
        if (file) fclose(file);
        return backend_error(sink, sink_user, "unknown native load failure");
    }
}

int32_t core_backend_run(void *, uint32_t operation, const uint8_t * request, size_t request_len,
                        const KoffEvents * events, KoffWrite sink, void * sink_user) noexcept {
    try {
        if (!request || !events || !sink) return backend_error(sink, sink_user, "invalid backend run arguments");
        const auto input = common_json::parse(std::string(reinterpret_cast<const char *>(request), request_len));
        const InferenceCallbacks listener{
            [events](int done, int total) { if (events->progress) events->progress(events->user, done, total); },
            [events](const std::string & text) {
                if (events->delta) events->delta(events->user, reinterpret_cast<const uint8_t *>(text.data()), text.size());
            },
        };
        const auto tools = input.at("tools").dump();
        const bool thinking = input.value("thinking", false);
        if (operation == KOFF_WARMUP) {
            return backend_result(warmup_model(input.at("system").get<std::string>(), tools, thinking,
                input.at("cache_dir").get<std::string>(), listener), sink, sink_user);
        }
        if (operation == KOFF_CHAT) {
            const int maximum = input.at("max_tokens").get<int>();
            if (maximum < 1 || maximum > 65536) return backend_error(sink, sink_user, "invalid token limit");
            return backend_result(chat_model(input.at("messages").dump(), tools, thinking, maximum, listener), sink, sink_user);
        }
        return backend_error(sink, sink_user, "unsupported operation");
    } catch (const std::exception & e) {
        return backend_error(sink, sink_user, e.what());
    } catch (...) {
        return backend_error(sink, sink_user, "unknown native run failure");
    }
}

void core_backend_prepare(void *) noexcept { prepare_operation(); }
void core_backend_cancel(void *) noexcept { cancel_operation(); }
void core_backend_destroy(void * user) noexcept {
    core_backend_unload(user);
    delete static_cast<CoreBackendOwner *>(user);
    core_backend_owned = false;
}

uint64_t create_core_backend() {
    bool expected = false;
    if (!core_backend_owned.compare_exchange_strong(expected, true)) return 0;
    if (g.model || g.ctx) { core_backend_owned = false; return 0; }
    std::unique_ptr<CoreBackendOwner> owner;
    try { owner = std::make_unique<CoreBackendOwner>(); }
    catch (...) { core_backend_owned = false; throw; }
    const KoffBackend backend{1, owner.get(), core_backend_load, core_backend_run, core_backend_prepare,
        core_backend_cancel, core_backend_unload, core_backend_destroy};
    const uint64_t handle = koff_core_create(&backend);
    if (handle) owner.release(); // ownership transfers only on success
    else core_backend_owned = false;
    return handle;
}

struct CoreResult {
    std::string bytes;
    bool failed = false;
};
void capture_core_result(void * user, const uint8_t * bytes, size_t size) noexcept {
    auto & result = *static_cast<CoreResult *>(user);
    if (!bytes || size > 1024 * 1024) { result.failed = true; return; }
    try { result.bytes.assign(reinterpret_cast<const char *>(bytes), size); }
    catch (...) { result.failed = true; }
}

void check_core_status(JNIEnv * env, int code, const char * action) {
    if (code == KOFF_OK) return;
    const auto cls = env->FindClass("java/lang/IllegalStateException");
    if (cls) {
        const auto message = std::string(action) + (code == KOFF_BUSY ? ": runtime is busy" : ": runtime is closed or invalid");
        env->ThrowNew(cls, message.c_str());
    }
}

struct CoreJniEvents {
    InferenceCallbacks callbacks;
};
void core_jni_progress(void * user, uint32_t done, uint32_t total) noexcept {
    try { static_cast<CoreJniEvents *>(user)->callbacks.progress(done, total); }
    catch (...) { cancel_operation(); }
}
void core_jni_delta(void * user, const uint8_t * bytes, size_t size) noexcept {
    try { static_cast<CoreJniEvents *>(user)->callbacks.delta(std::string(reinterpret_cast<const char *>(bytes), size)); }
    catch (...) { cancel_operation(); }
}

jbyteArray run_core_jni(JNIEnv * env, uint64_t handle, uint32_t operation, const common_json & request, jobject listener) {
    CoreJniEvents user{jni_callbacks(env, listener)};
    const KoffEvents events{core_jni_progress, core_jni_delta, &user};
    const auto input = request.dump();
    CoreResult result;
    koff_core_run(handle, operation, reinterpret_cast<const uint8_t *>(input.data()), input.size(), &events,
                  capture_core_result, &result);
    if (env->ExceptionCheck()) return nullptr;
    return to_bytes(env, result.failed || result.bytes.empty() ? error_json("missing or oversized Core result") : result.bytes);
}

} // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_dev_koffient_sdk_NativeBridge_create(JNIEnv * env, jobject) try {
    const auto handle = create_core_backend();
    if (!handle) {
        const auto cls = env->FindClass("java/lang/IllegalStateException");
        if (cls) env->ThrowNew(cls, "This backend supports one live KoffientRuntime per process");
    }
    return handle;
} catch (...) {
    check_core_status(env, KOFF_BACKEND, "create");
    return 0;
}

extern "C" JNIEXPORT void JNICALL
Java_dev_koffient_sdk_NativeBridge_prepare(JNIEnv * env, jobject, jlong handle) {
    check_core_status(env, koff_core_prepare(handle), "prepare");
}
extern "C" JNIEXPORT void JNICALL
Java_dev_koffient_sdk_NativeBridge_cancel(JNIEnv * env, jobject, jlong handle) {
    const int code = koff_core_cancel(handle);
    if (code != KOFF_INVALID) check_core_status(env, code, "cancel");
}
extern "C" JNIEXPORT void JNICALL
Java_dev_koffient_sdk_NativeBridge_unload(JNIEnv * env, jobject, jlong handle) {
    check_core_status(env, koff_core_unload(handle), "unload");
}
extern "C" JNIEXPORT void JNICALL
Java_dev_koffient_sdk_NativeBridge_close(JNIEnv * env, jobject, jlong handle) {
    check_core_status(env, koff_core_close(handle), "close");
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_dev_koffient_sdk_NativeBridge_load(JNIEnv * env, jobject, jlong handle, jbyteArray path, jint context,
                                       jint threads, jboolean kv_q8, jlong cpu_mask) try {
    const auto input = from_bytes(env, path);
    const KoffLoadOptions options{static_cast<uint32_t>(context), static_cast<uint32_t>(threads),
        static_cast<uint32_t>(kv_q8), 0, static_cast<uint64_t>(cpu_mask)};
    CoreResult result;
    koff_core_load(handle, reinterpret_cast<const uint8_t *>(input.data()), input.size(), &options, capture_core_result, &result);
    return to_bytes(env, result.failed || result.bytes.empty() ? error_json("missing or oversized Core result") : result.bytes);
} catch (const std::exception & e) { return to_bytes(env, error_json(e.what())); }
catch (...) { return to_bytes(env, error_json("native load failed")); }

extern "C" JNIEXPORT jbyteArray JNICALL
Java_dev_koffient_sdk_NativeBridge_warmup(JNIEnv * env, jobject, jlong handle, jbyteArray system, jbyteArray tools,
                                         jboolean thinking, jbyteArray cache_dir, jobject listener) try {
    const auto tools_text = from_bytes(env, tools);
    const common_json request{{"system", from_bytes(env, system)}, {"tools", common_json::parse(tools_text.empty() ? "[]" : tools_text)},
        {"thinking", static_cast<bool>(thinking)}, {"cache_dir", from_bytes(env, cache_dir)}};
    return run_core_jni(env, handle, KOFF_WARMUP, request, listener);
} catch (const std::exception & e) { return to_bytes(env, error_json(e.what())); }
catch (...) { return to_bytes(env, error_json("native warmup failed")); }

extern "C" JNIEXPORT jbyteArray JNICALL
Java_dev_koffient_sdk_NativeBridge_chat(JNIEnv * env, jobject, jlong handle, jbyteArray messages, jbyteArray tools,
                                       jboolean thinking, jint max_tokens, jobject listener) try {
    const auto tools_text = from_bytes(env, tools);
    const common_json request{{"messages", common_json::parse(from_bytes(env, messages))},
        {"tools", common_json::parse(tools_text.empty() ? "[]" : tools_text)},
        {"thinking", static_cast<bool>(thinking)}, {"max_tokens", max_tokens}};
    return run_core_jni(env, handle, KOFF_CHAT, request, listener);
} catch (const std::exception & e) { return to_bytes(env, error_json(e.what())); }
catch (...) { return to_bytes(env, error_json("native chat failed")); }
