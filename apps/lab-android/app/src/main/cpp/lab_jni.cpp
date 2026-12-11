// JNI bridge of the Koffient Lab app: one model, one sequence, prompt prefix reuse, tool-call parsing.
//
// What it implements is the model side of docs/models/sdk-runtime-requirements.md:
//  - load without mmap (LLAMA_LOAD_MODE_NONE), flash attention off, K cache q8_0 (or f16) and V cache f16,
//    a persistent thread pool on the big cores outside a single-core prime cluster (Device.kt);
//  - the model's own chat template from the GGUF, tools passed to the template, the answer parsed back into
//    content and tool calls by llama.cpp's chat session (the same path llama-server uses);
//  - the KV state of the longest common token prefix is kept between requests, so the fixed system prompt and
//    tool definitions are computed once;
//  - greedy sampling with no penalties.
// Strings cross JNI as UTF-8 byte arrays (JNI's modified UTF-8 breaks on characters outside the BMP).

#include <jni.h>
#include <android/log.h>

#include <sched.h>
#include <sys/stat.h>
#include <utime.h>
#include <malloc.h>
#include <dirent.h>
#include <cerrno>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <functional>

#include "llama.h"
#include "ggml-cpu.h"
#include "common.h"
#include "chat.h"
#include "chat_policy.h"
#include "cache_policy.h"
#include "checkpoint_file.h"
#include "thread_policy.h"
#include "json_text.h"

#define TAG "koffient-lab"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

namespace {

using clk = std::chrono::steady_clock;

struct InferenceCallbacks {
    std::function<void(int, int)> progress;
    std::function<void(const std::string &)> delta;
};

struct CpuCapacityProbe {
    uint64_t mask;
    std::string path;
    bool failure_logged = false;
};

struct Lab {
    llama_model *             model = nullptr;
    llama_context *           ctx   = nullptr;
    llama_sampler *           smpl  = nullptr;
    common_chat_templates_ptr tmpls;
    std::vector<llama_token>  cached;  // tokens whose KV entries are in sequence 0, in order
    std::vector<llama_token>  prefix;  // token IDs only; the fixed-prefix tensor snapshot stays on disk
    std::string               prefix_path;
    lab::CheckpointReceipt    prefix_receipt;
    std::string               cache_dir;
    lab::HistoryWindow        window;
    lab::CheckpointInfo       recent_info;
    lab::CheckpointReceipt    recent_receipt;
    std::vector<llama_token>   recent_tokens;
    bool                      recent_checked = false;
    bool                      snapshot_dirty = false;
    uint64_t                  model_identity = 0;
    int                       n_ctx = 0;
    bool                      kv_q8 = false;
    int                       requested_threads = 0;
    int                       active_threads = 0;
    uint64_t                  cpu_mask = 0;
    int64_t                   capacity_checked = 0;
    std::vector<CpuCapacityProbe> capacity_probes;
    ggml_threadpool *         pool  = nullptr;
};

Lab               g;
std::atomic<bool> g_cancel{false};
std::atomic<bool> g_timed_out{false};
std::atomic<int64_t> g_last_progress{0}, g_started{0};
bool              g_backend = false;
#ifdef KOFFIENT_USE_CORE
std::atomic<bool> core_backend_owned{false};
#endif

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(clk::now().time_since_epoch()).count();
}

void discover_cpu_capacity(uint64_t mask, int requested) {
    g.requested_threads = requested;
    g.active_threads = requested;
    g.cpu_mask = mask;
#ifdef __ANDROID__
    uint64_t discovered = 0;
    for (int cpu = 0; cpu < 64; ++cpu) {
        const uint64_t bit = uint64_t{1} << cpu;
        if (!(mask & bit) || (discovered & bit)) continue;
        const auto root = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        FILE * topology = fopen((root + "/cpufreq/related_cpus").c_str(), "r");
        if (!topology) {
            LOGI("CPU capacity topology cpu%d unavailable: %s; keeping configured limit", cpu, strerror(errno));
            continue;
        }
        char line[512] {};
        const bool read = fgets(line, sizeof line, topology) != nullptr;
        fclose(topology);
        const uint64_t cluster = read ? lab::related_cpu_mask(line) : 0;
        if (!cluster || (cluster & mask) != cluster) continue;
        discovered |= cluster;
        g.capacity_probes.push_back({cluster, root + "/core_ctl/active_cpus"});
    }
#endif
}

// Called only by the inference thread between completed graphs. Qualcomm core_ctl can isolate a
// CPU while online and affinity masks still include it. More active ggml workers than scheduled
// cores can spend nearly all their time in its spin barrier when the screen is off.
void update_cpu_capacity() {
    const auto now = now_ms();
    if (!g.ctx || now - g.capacity_checked < 1000) return;
    g.capacity_checked = now;
    std::vector<lab::ClusterCapacity> capacities;
    for (auto & probe : g.capacity_probes) {
        FILE * file = fopen(probe.path.c_str(), "r");
        if (!file) {
            if (!probe.failure_logged) {
                LOGI("CPU capacity %s unavailable: %s; keeping configured limit", probe.path.c_str(), strerror(errno));
                probe.failure_logged = true;
            }
            continue;
        }
        int active = 0;
        const bool read = fscanf(file, "%d", &active) == 1;
        fclose(file);
        if (read) capacities.push_back({probe.mask, active});
        else if (!probe.failure_logged) {
            LOGI("CPU capacity %s unreadable; keeping configured limit", probe.path.c_str());
            probe.failure_logged = true;
        }
    }
    const int threads = lab::active_thread_budget(g.requested_threads, g.cpu_mask, capacities);
    if (threads != g.active_threads) {
        llama_set_n_threads(g.ctx, threads, threads);
        LOGI("CPU capacity: active decode threads %d -> %d, requested %d, affinity 0x%llx",
            g.active_threads, threads, g.requested_threads, static_cast<unsigned long long>(g.cpu_mask));
        g.active_threads = threads;
    }
}

void progress() { g_last_progress = now_ms(); }

bool should_abort() {
    if (g_cancel) return true;
    const auto now = now_ms();
    if (now - g_last_progress.load() > 120000 || now - g_started.load() > 15 * 60 * 1000) g_timed_out = true;
    return g_timed_out;
}

const char * abort_reason() { return g_timed_out ? "timeout" : "cancel"; }

std::string aborted_json() {
    return std::string("{\"ok\":true,\"content\":\"\",\"tool_calls\":[],\"stop\":\"") + abort_reason() + "\"}";
}

void clear_cache() {
    if (g.ctx) llama_memory_clear(llama_get_memory(g.ctx), true);
    g.cached.clear();
}

// b12199 removes the failed ubatch before returning code 2. Only preserve plain KV caches when
// its positions prove that exactly the previously successful tokens remain. Recurrent state may
// have been updated in place and cannot be established as valid from positions alone.
void recover_decode_error(int code) {
    const auto mem = llama_get_memory(g.ctx);
    const auto last = g.cached.empty() ? -1 : static_cast<llama_pos>(g.cached.size() - 1);
    if (code == 2 && !llama_model_is_recurrent(g.model) && !llama_model_is_hybrid(g.model) &&
        llama_memory_seq_pos_max(mem, 0) == last &&
        llama_memory_seq_pos_min(mem, 0) == (g.cached.empty() ? -1 : 0)) {
        LOGI("decode aborted: retaining %zu verified KV tokens", g.cached.size());
        return;
    }
    clear_cache();
}

double ms_since(clk::time_point t) {
    return std::chrono::duration<double, std::milli>(clk::now() - t).count();
}

long resident_kb() {
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "VmRSS: %ld kB", &kb) == 1) break;
    }
    fclose(f);
    return kb;
}

int purge_allocator() {
#ifdef __ANDROID__
    return mallopt(M_PURGE, 0); // Android API 28+, app minSdk 31
#else
    return malloc_trim(0);
#endif
}

struct ProgressLog {
    const char * phase;
    int64_t last_time = now_ms();
    size_t last_tokens = 0;
    void update(size_t done, size_t total) {
        const auto now = now_ms();
        if (done - last_tokens < 64 && now - last_time < 10000 && done != total) return;
        LOGI("progress %s: %zu/%zu tokens, RSS %ld KiB", phase, done, total, resident_kb());
        last_time = now;
        last_tokens = done;
    }
};

uint64_t cache_identity() {
    const uint64_t settings[] = {g.model_identity, static_cast<uint64_t>(g.n_ctx), static_cast<uint64_t>(g.kv_q8)};
    return lab::hash_bytes(settings, sizeof settings);
}

void save_recent();

std::string from_bytes(JNIEnv * env, jbyteArray a) {
    if (a == nullptr) return {};
    const jsize n = env->GetArrayLength(a);
    std::string s(static_cast<size_t>(n), '\0');
    env->GetByteArrayRegion(a, 0, n, reinterpret_cast<jbyte *>(s.data()));
    return s;
}

jbyteArray to_bytes(JNIEnv * env, const std::string & s) {
    if (env->ExceptionCheck()) return nullptr;
    jbyteArray a = env->NewByteArray(static_cast<jsize>(s.size()));
    if (!a) return nullptr;
    env->SetByteArrayRegion(a, 0, static_cast<jsize>(s.size()), reinterpret_cast<const jbyte *>(s.data()));
    return a;
}

std::string esc(const std::string & s) {
    return lab::escape_json_text(s);
}

std::string msg_json(const common_chat_msg & m) {
    std::string o = "{\"content\":\"" + esc(m.content) + "\",\"reasoning\":\"" + esc(m.reasoning_content) +
                    "\",\"tool_calls\":[";
    for (size_t i = 0; i < m.tool_calls.size(); ++i) {
        const auto & tc = m.tool_calls[i];
        if (i) o += ",";
        o += "{\"name\":\"" + esc(tc.name) + "\",\"arguments\":\"" + esc(tc.arguments) + "\",\"id\":\"" +
             esc(tc.id) + "\"}";
    }
    return o + "]";
}

std::string error_json(const std::string & e) {
    return "{\"ok\":false,\"error\":\"" + esc(e) + "\"}";
}

void free_all() {
    if (g.smpl)  { llama_sampler_free(g.smpl); g.smpl = nullptr; }
    if (g.ctx)   { llama_free(g.ctx);          g.ctx = nullptr; }
    if (g.pool)  { ggml_threadpool_free(g.pool); g.pool = nullptr; }
    g.tmpls.reset();
    if (g.model) { llama_model_free(g.model);  g.model = nullptr; }
    g.cached.clear();
    g.prefix.clear();
    g.prefix_path.clear();
    g.prefix_receipt = {};
    g.cache_dir.clear();
    g.window = {};
    g.recent_info = {};
    g.recent_receipt = {};
    g.recent_tokens.clear();
    g.recent_checked = false;
    g.snapshot_dirty = false;
    g.model_identity = 0;
    g.n_ctx = 0;
    g.requested_threads = 0;
    g.active_threads = 0;
    g.cpu_mask = 0;
    g.capacity_checked = 0;
    g.capacity_probes.clear();
}

void android_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        __android_log_print(level == GGML_LOG_LEVEL_ERROR ? ANDROID_LOG_ERROR : ANDROID_LOG_WARN, "llama", "%s", text);
    }
}

}  // namespace

static std::string load_model(const std::string & path, int n_ctx, int n_threads,
                              bool kv_q8, uint64_t cpu_mask, FILE * file = nullptr) try {
    const auto t0 = clk::now();
    // Kotlin has already relinquished the old model when submitting a replacement, even if Stop
    // happens before this call reaches the worker. Never leave that old allocation unreachable.
    free_all();
    // Rust may have spent over the inactivity window validating the container. Entering the
    // backend is progress; preserve explicit cancellation and the overall operation deadline.
    progress();
    if (should_abort()) {
        purge_allocator();
        return error_json(g_timed_out ? "model loading timed out" : "cancelled");
    }
    // Pin the engine thread to the big cores; ggml's worker threads are created from it and inherit the mask.
    // Without this the scheduler puts some of the 4 workers of an app on the little cores, and since the workers
    // wait for each other on every token, generation ran at 7 tok/s instead of ~22 (llama-bench used taskset f0).
    if (cpu_mask != 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c = 0; c < 64; ++c) if (cpu_mask & (1LL << c)) CPU_SET(c, &set);
        const int rc = sched_setaffinity(0, sizeof set, &set);
        LOGI("affinity mask 0x%llx: %s", static_cast<unsigned long long>(cpu_mask), rc == 0 ? "ok" : strerror(errno));
    }
    if (!g_backend) {
        llama_log_set(android_log, nullptr);
        llama_backend_init();
        g_backend = true;
    }

    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = [](float, void *) { if (should_abort()) return false; progress(); return true; };
    mp.load_mode = LLAMA_LOAD_MODE_NONE;  // with mmap the repacked weights and the file pages are both resident
    g.model = file ? llama_model_load_from_file_ptr(file, mp) : llama_model_load_from_file(path.c_str(), mp);
    if (!g.model) {
        purge_allocator();
        return error_json(should_abort() ? (g_timed_out ? "model loading timed out" : "cancelled") : "cannot load " + path);
    }

    llama_context_params cp = llama_context_default_params();
    cp.abort_callback  = [](void *) { return should_abort(); };
    cp.n_ctx           = static_cast<uint32_t>(n_ctx);
    cp.n_batch         = lab::prompt_batch;
    cp.n_ubatch        = lab::prompt_batch;
    cp.n_threads       = n_threads;
    cp.n_threads_batch = n_threads;
    // Flash attention off: on a phone CPU it slows generation with a long context (OnePlus 9R, Granite, six-tool
    // prompt of ~1300 tokens: 9.6 -> 13.1 tok/s without it). A quantised V cache needs flash attention, so only K is
    // q8_0; quality of this setup was checked (docs/models/METHODOLOGY.md).
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k          = kv_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    cp.type_v          = GGML_TYPE_F16;
    g.ctx = llama_init_from_model(g.model, cp);
    if (!g.ctx) {
        free_all();
        return error_json("cannot create a context");
    }
    g.n_ctx = static_cast<int>(llama_n_ctx(g.ctx));
    g.kv_q8 = kv_q8;
    struct stat model_stat {};
    if ((file ? fstat(fileno(file), &model_stat) : stat(path.c_str(), &model_stat)) == 0) {
        g.model_identity = lab::model_cache_identity(path, model_stat.st_size, model_stat.st_ino,
            model_stat.st_mtim.tv_sec, model_stat.st_mtim.tv_nsec,
            model_stat.st_ctim.tv_sec, model_stat.st_ctim.tv_nsec);
    }

    // A persistent thread pool. Without one ggml creates n_threads-1 new threads for every graph, i.e. for every
    // generated token; in the app that cost ~90 ms per token (7 tok/s instead of ~22). llama-bench and llama-server
    // attach a pool, which is why their numbers were fine.
    ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
    // Sleeping idle workers must not compete with the smaller graph after adaptive capping.
    // This affects inter-graph polling only; active-graph spin barriers are handled by the cap.
    tpp.poll = 0;
    for (int c = 0; c < 64 && c < GGML_MAX_N_THREADS; ++c) tpp.cpumask[c] = (cpu_mask & (1LL << c)) != 0;
    g.pool = ggml_threadpool_new(&tpp);
    if (g.pool) llama_attach_threadpool(g.ctx, g.pool, g.pool);
    LOGI("thread pool: %s, %d threads", g.pool ? "attached" : "FAILED", n_threads);
    discover_cpu_capacity(cpu_mask, n_threads);
    update_cpu_capacity();

    g.smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(g.smpl, llama_sampler_init_greedy());

    g.tmpls = common_chat_templates_init(g.model, "");

    char desc[256] = {0};
    llama_model_desc(g.model, desc, sizeof desc);
    const double load_ms = ms_since(t0);
    LOGI("loaded %s (%s), n_ctx %d, batch %d, threads %d, K %s, V f16, flash attention off, %.0f ms", path.c_str(), desc,
         g.n_ctx, lab::prompt_batch, n_threads, kv_q8 ? "q8_0" : "f16", load_ms);
    char buf[128];
    snprintf(buf, sizeof buf, "{\"ok\":true,\"load_ms\":%.1f,\"n_ctx\":%d,\"desc\":\"", load_ms, g.n_ctx);
    return std::string(buf) + esc(desc) + "\"}";
} catch (const std::exception & e) {
    free_all();
    return error_json(e.what());
}

static void unload_model() {
    const auto started = clk::now();
    const long before = resident_kb();
    try { save_recent(); }
    catch (const std::exception & e) { LOGE("recent checkpoint skipped: %s", e.what()); }
    free_all();
    // free() alone can leave the model's pages in the allocator cache. Android's supported purge
    // operation returns unused pages to the kernel; run it only on explicit unload, off the UI thread.
    const int purged = purge_allocator();
    LOGI("unloaded in %.0f ms: RSS %ld -> %ld KiB, allocator purge %d", ms_since(started), before, resident_kb(), purged);
}

static void cancel_operation() {
    g_cancel = true;
}

static void prepare_operation() {
    g_cancel = false;
    g_timed_out = false;
    g_started = now_ms();
    progress();
}

extern "C" JNIEXPORT jlong JNICALL
Java_dev_koffient_lab_LlamaNative_rssKb(JNIEnv *, jobject) {
    return resident_kb();
}

namespace {

// Renders OpenAI-style messages and tools with the model's template and tokenizes the prompt.
bool render(const std::string & messages, const std::string & tools_s, bool enable_thinking,
            common_chat_session & session, std::vector<llama_token> & toks, std::string & err) {
    const llama_vocab * vocab = llama_model_get_vocab(g.model);
    try {
        common_chat_templates_inputs in;
        in.messages = common_chat_msgs_parse_oaicompat(common_json::parse(messages));
        if (!tools_s.empty()) {
            const common_json tools = common_json::parse(tools_s);
            if (tools.is_array() && tools.size() > 0) in.tools = common_chat_tools_parse_oaicompat(tools);
        }
        in.add_generation_prompt = true;
        in.use_jinja             = true;
        in.parallel_tool_calls   = true;
        in.enable_thinking       = enable_thinking;
        // Parsing and requesting reasoning are independent. NONE tells the upstream parser to
        // inline even the template's empty <think> prefill into content when thinking is disabled.
        in.reasoning_format      = COMMON_REASONING_FORMAT_DEEPSEEK;
        session = common_chat_session(g.tmpls.get(), vocab, in);
    } catch (const std::exception & e) {
        err = std::string("template: ") + e.what();
        return false;
    }
    toks = common_tokenize(vocab, session.prompt().str(), true, true);
    const llama_token bos = llama_vocab_bos(vocab);
    if (toks.size() >= 2 && toks[0] == bos && toks[1] == bos) toks.erase(toks.begin());  // template already had BOS
    return true;
}

// Stream the checkpoint into native memory; never keep another full KV snapshot in the app heap.
bool restore_prefix() {
    g.prefix_receipt = {};
    if (g.prefix_path.empty() || g.prefix.empty()) return false;
    struct stat status {};
    if (stat(g.prefix_path.c_str(), &status) != 0) return false;
    lab::CheckpointInfo info;
    if (!lab::inspect_checkpoint(g.prefix_path, lab::max_prefix_file_bytes, info) ||
        info.kind != 1 || info.identity != cache_identity() || info.tokens != g.prefix.size()) {
        remove(g.prefix_path.c_str());
        return false;
    }
    clear_cache();
    std::vector<llama_token> got(g.prefix.size());
    size_t n_got = 0;
    const auto started = clk::now();
    const size_t read = llama_state_seq_load_file(g.ctx, g.prefix_path.c_str(), 0, got.data(), got.size(), &n_got);
    if (read == info.state_bytes && n_got == g.prefix.size() && got == g.prefix &&
        llama_memory_seq_pos_max(llama_get_memory(g.ctx), 0) == static_cast<llama_pos>(n_got - 1)) {
        g.cached = g.prefix;
        // Pruning uses lastModified as LRU, so a frequently restored prefix must remain recent.
        utime(g.prefix_path.c_str(), nullptr);
        g.prefix_receipt.remember(g.prefix_path, cache_identity(), g.prefix.size(),
            info.state_bytes + lab::checkpoint_trailer_bytes);
        progress();
        LOGI("prefix: %zu tokens restored from disk in %.0f ms", n_got, ms_since(started));
        return true;
    }
    clear_cache();
    remove(g.prefix_path.c_str());
    LOGE("prefix: invalid checkpoint removed, recomputing");
    return false;
}

// Account for the new temporary file as well as an existing atomic-replacement target. Only
// disposable native cache files are eligible; chat history lives in a separate directory.
bool make_cache_space(size_t reserved) {
    if (g.cache_dir.empty() || reserved > lab::max_cache_bytes) return false;
    struct Entry { std::string path; uint64_t bytes; time_t modified; };
    std::vector<Entry> files;
    uint64_t used = 0;
    DIR * dir = opendir(g.cache_dir.c_str());
    if (!dir) return false;
    while (const auto * entry = readdir(dir)) {
        const std::string name = entry->d_name;
        if (name.rfind("prefix-", 0) != 0 && name.rfind("recent-v1.bin", 0) != 0) continue;
        const std::string path = g.cache_dir + "/" + name;
        struct stat info {};
        if (stat(path.c_str(), &info) != 0 || !S_ISREG(info.st_mode)) continue;
        used += info.st_size;
        files.push_back({path, static_cast<uint64_t>(info.st_size), info.st_mtime});
    }
    closedir(dir);
    std::sort(files.begin(), files.end(), [](const Entry & a, const Entry & b) { return a.modified < b.modified; });
    for (const auto & file : files) {
        if (used + reserved <= lab::max_cache_bytes) return true;
        if (file.path == g.prefix_path) continue;
        if (remove(file.path.c_str()) == 0) used -= file.bytes;
    }
    return used + reserved <= lab::max_cache_bytes;
}

size_t save_checkpoint(const std::string & path, const std::vector<llama_token> & tokens,
                       lab::CheckpointInfo info, size_t budget) {
    if (path.empty() || tokens.empty() || g_cancel || g_timed_out) return 0;
    const size_t state_size = llama_state_seq_get_size(g.ctx, 0);
    const size_t header_size = 3 * sizeof(uint32_t) + tokens.size() * sizeof(llama_token) + lab::checkpoint_trailer_bytes;
    if (state_size == 0 || header_size >= budget || state_size > budget - header_size) {
        LOGI("checkpoint kind %llu: %zu bytes exceed %zu MiB budget", static_cast<unsigned long long>(info.kind),
            state_size + header_size, budget / (1024 * 1024));
        return 0;
    }
    if (!make_cache_space(state_size + header_size)) return 0;
    const std::string temporary = path + ".tmp";
    const auto write_started = clk::now();
    const size_t saved = llama_state_seq_save_file(g.ctx, temporary.c_str(), 0, tokens.data(), tokens.size());
    const double write_ms = ms_since(write_started);
    const auto seal_started = clk::now();
    struct stat written {};
    // A killed process leaves an unused .tmp, never a partial checkpoint under the live cache key.
    // get_size() includes an in-memory transport header that save_file() does not write. Validate
    // the file API's own byte count against stat, rather than assuming those formats are identical.
    size_t sealed = 0;
    if (saved > 0 && stat(temporary.c_str(), &written) == 0 && static_cast<uint64_t>(written.st_size) == saved &&
        !g_cancel && !g_timed_out) sealed = lab::seal_checkpoint(temporary, info, budget);
    LOGI("checkpoint kind %llu: write %.0f ms, checksum+fsync %.0f ms, %zu bytes",
        static_cast<unsigned long long>(info.kind), write_ms, ms_since(seal_started), sealed);
    if (sealed == 0 || g_cancel || g_timed_out || rename(temporary.c_str(), path.c_str()) != 0) {
        remove(temporary.c_str());
        return 0;
    }
    return sealed;
}

size_t save_prefix() {
    g.prefix_receipt = {};
    const size_t saved = save_checkpoint(g.prefix_path, g.prefix, {1, cache_identity(), g.prefix.size()}, lab::max_prefix_file_bytes);
    if (saved) g.prefix_receipt.remember(g.prefix_path, cache_identity(), g.prefix.size(), saved);
    return saved;
}

std::string cache_status_json() {
    struct stat info {};
    const uint64_t bytes = !g.prefix_path.empty() && stat(g.prefix_path.c_str(), &info) == 0 ? info.st_size : 0;
    return ",\"cache_persisted\":" + std::string(bytes > 0 ? "true" : "false") +
        ",\"cache_bytes\":" + std::to_string(bytes) + ",\"cache_limit_bytes\":" + std::to_string(lab::max_prefix_file_bytes);
}

std::string with_cache_status(std::string json) {
    json.pop_back();
    return json + cache_status_json() + "}";
}

void save_recent() {
    if (!g.ctx || !g.snapshot_dirty || g.cached.size() <= g.prefix.size() || g.cache_dir.empty() || g_cancel || g_timed_out) return;
    const auto started = clk::now();
    const std::string recent_path = g.cache_dir + "/recent-v1.bin";
    const bool usable_prefix = g.prefix_receipt.matches(g.prefix_path, cache_identity(), g.prefix.size());
    const bool matching_prefix = g.cached.size() >= g.prefix.size() &&
        std::equal(g.prefix.begin(), g.prefix.end(), g.cached.begin());
    if (lab::skip_redundant_recent(g.prefix_receipt.status.st_size, g.prefix.size(), g.cached.size(),
                                  usable_prefix, matching_prefix, g.window.dropped_turns != 0)) {
        // A previous branch's snapshot is disposable. History itself is saved by Kotlin, separately.
        if (remove(recent_path.c_str()) == 0 || errno == ENOENT) {
            remove((recent_path + ".tmp").c_str());
            g.recent_tokens.clear(); g.recent_info = {}; g.recent_receipt = {}; g.recent_checked = true;
            g.snapshot_dirty = false;
            LOGI("recent checkpoint: skipped short tail %zu tokens; verified prefix %zu tokens, %lld bytes unchanged",
                g.cached.size() - g.prefix.size(), g.prefix.size(), static_cast<long long>(g.prefix_receipt.status.st_size));
            return;
        }
        LOGI("recent checkpoint: stale snapshot removal failed (%d), saving replacement", errno);
    }
    lab::CheckpointInfo info{2, cache_identity(), g.cached.size(), g.window.dropped_turns,
        g.window.prefix_messages, g.window.prefix_hash};
    const bool matching_ancestor = g.recent_info.kind == 2 && g.recent_info.identity == info.identity &&
        g.recent_info.tokens == g.recent_tokens.size() && g.cached.size() >= g.recent_tokens.size() &&
        std::equal(g.recent_tokens.begin(), g.recent_tokens.end(), g.cached.begin());
    if (lab::retain_recent_ancestor(g.recent_receipt.status.st_size, g.recent_tokens.size(), g.cached.size(),
            g.recent_receipt.matches(recent_path, info.identity, g.recent_tokens.size()),
            matching_ancestor, lab::same_checkpoint_window(g.recent_info, info))) {
        // Keep its timestamp and contents untouched. The separately persisted full chat history
        // rebuilds only this bounded cumulative tail after the next fully validated restore.
        g.snapshot_dirty = false;
        LOGI("recent checkpoint: retained verified ancestor %zu tokens, %lld bytes; cumulative tail %zu tokens",
            g.recent_tokens.size(), static_cast<long long>(g.recent_receipt.status.st_size),
            g.cached.size() - g.recent_tokens.size());
        return;
    }
    g.recent_receipt = {};
    const size_t saved = save_checkpoint(recent_path, g.cached, info, lab::max_recent_file_bytes);
    if (saved > 0) {
        g.snapshot_dirty = false;
        info.state_bytes = saved - lab::checkpoint_trailer_bytes;
        g.recent_info = info; g.recent_tokens = g.cached; g.recent_checked = true;
        g.recent_receipt.remember(recent_path, info.identity, info.tokens, saved);
    }
    LOGI("recent checkpoint: %zu tokens, %zu bytes saved in %.0f ms", g.cached.size(), saved, ms_since(started));
}

bool recent_prefix_matches_discard_hint(const std::string & path, uint64_t tokens) {
    if (g.prefix.empty() || tokens < g.prefix.size() || tokens > static_cast<uint64_t>(g.n_ctx)) return false;
    FILE * file = fopen(path.c_str(), "rb");
    if (!file) return false;
    uint32_t header[3] {};
    bool match = fread(header, sizeof header, 1, file) == 1 && header[0] == LLAMA_STATE_SEQ_MAGIC &&
        header[1] == LLAMA_STATE_SEQ_VERSION && header[2] == tokens;
    std::array<llama_token, lab::prompt_batch> buffer;
    for (size_t i = 0; match && i < g.prefix.size(); i += buffer.size()) {
        const size_t count = std::min(buffer.size(), g.prefix.size() - i);
        match = fread(buffer.data(), sizeof(llama_token), count, file) == count &&
            std::equal(buffer.begin(), buffer.begin() + count, g.prefix.begin() + i);
    }
    fclose(file);
    return match;
}

void inspect_recent() {
    if (g.recent_checked || g.cache_dir.empty()) return;
    g.recent_checked = true;
    g.recent_receipt = {};
    const std::string path = g.cache_dir + "/recent-v1.bin";
    lab::CheckpointInfo hint;
    if (g.prefix_receipt.matches(g.prefix_path, cache_identity(), g.prefix.size()) &&
        lab::read_checkpoint_discard_hint(path, lab::max_recent_file_bytes, hint) &&
        hint.kind == 2 && hint.identity == cache_identity() &&
        lab::skip_redundant_recent(g.prefix_receipt.status.st_size, g.prefix.size(), hint.tokens,
                                   true, true, hint.dropped_turns != 0) &&
        recent_prefix_matches_discard_hint(path, hint.tokens)) {
        // Upgrade path for an older short-tail snapshot. Hint fields are never copied into
        // g.recent_info or used to select a history window; the entire file is only discarded.
        if (remove(path.c_str()) == 0 || errno == ENOENT) {
            LOGI("recent checkpoint: discarded redundant short-tail snapshot before checksum");
            return;
        }
    }
    lab::CheckpointInfo info;
    if (!lab::inspect_checkpoint(path, lab::max_recent_file_bytes, info) || info.kind != 2 ||
        info.identity != cache_identity() || info.tokens == 0 || info.tokens > static_cast<uint64_t>(g.n_ctx)) return;
    FILE * file = fopen(path.c_str(), "rb");
    if (!file) return;
    uint32_t header[3] {};
    std::vector<llama_token> tokens(info.tokens);
    const bool ok = fread(header, sizeof header, 1, file) == 1 && header[0] == LLAMA_STATE_SEQ_MAGIC &&
        header[1] == LLAMA_STATE_SEQ_VERSION && header[2] == info.tokens &&
        fread(tokens.data(), sizeof(llama_token), tokens.size(), file) == tokens.size();
    fclose(file);
    if (ok) { g.recent_info = info; g.recent_tokens = std::move(tokens); }
}

size_t common_tokens(const std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    size_t n = 0;
    while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
    return n;
}

void restore_recent_if_better(const std::vector<llama_token> & prompt) {
    if (g.recent_tokens.empty()) return;
    size_t reusable = common_tokens(g.recent_tokens, prompt);
    if (reusable == prompt.size() && reusable > 0) --reusable;
    if (reusable <= common_tokens(g.cached, prompt) || reusable <= g.prefix.size()) return;
    if (reusable < g.recent_tokens.size() && (llama_model_is_recurrent(g.model) || llama_model_is_hybrid(g.model))) return;
    const std::string path = g.cache_dir + "/recent-v1.bin";
    // The metadata was checked earlier in this operation. Kotlin pruning and native calls are
    // serialized around operations; verify again to reject replacement/truncation before restore.
    lab::CheckpointInfo info;
    g.recent_receipt = {};
    if (!lab::inspect_checkpoint(path, lab::max_recent_file_bytes, info) || info.kind != 2 || info.identity != cache_identity() ||
        info.state_bytes != g.recent_info.state_bytes || info.tokens != g.recent_tokens.size() ||
        !lab::same_checkpoint_window(info, g.recent_info)) return;
    clear_cache();
    std::vector<llama_token> tokens(g.recent_tokens.size());
    size_t count = 0;
    const auto started = clk::now();
    if (llama_state_seq_load_file(g.ctx, path.c_str(), 0, tokens.data(), tokens.size(), &count) == info.state_bytes &&
        count == tokens.size() && tokens == g.recent_tokens &&
        llama_memory_seq_pos_max(llama_get_memory(g.ctx), 0) == static_cast<llama_pos>(count - 1)) {
        g.cached = std::move(tokens);
        g.snapshot_dirty = false;
        utime(path.c_str(), nullptr);
        g.recent_receipt.remember(path, info.identity, info.tokens, info.state_bytes + lab::checkpoint_trailer_bytes);
        LOGI("recent checkpoint: %zu tokens restored in %.0f ms", count, ms_since(started));
    } else {
        clear_cache();
        remove(path.c_str());
        g.recent_tokens.clear();
    }
}

}  // namespace

// Computes the fixed prompt prefix (system prompt + tools, as the template renders them before any user turn) once
// and keeps it in the KV cache; the state is saved to <cacheDir>/prefix-<hash>.bin and restored from there next time.
// The prefix is found by rendering two conversations that differ only in the user message and taking the common
// token prefix. listener: onProgress(done, total). Returns {"ok","restored","prefix_tokens","ms"} or an error.
static std::string warmup_model(const std::string & system, const std::string & tools, bool enable_thinking,
                                const std::string & cache_dir, const InferenceCallbacks & listener) try {
    if (!g.ctx) return error_json("no model loaded");
    if (should_abort()) return error_json(g_timed_out ? "prompt warmup timed out" : "cancelled");
    progress();
    const auto  t0          = clk::now();
    const auto  conv        = [&](const char * u) {
        return "[{\"role\":\"system\",\"content\":\"" + esc(system) + "\"},{\"role\":\"user\",\"content\":\"" + u + "\"}]";
    };
    common_chat_session s1, s2;
    std::vector<llama_token> a, b;
    std::string err;
    if (!render(conv("first question"), tools, enable_thinking, s1, a, err) ||
        !render(conv("another one"), tools, enable_thinking, s2, b, err)) {
        return error_json(err);
    }
    size_t n = 0;
    while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
    if (n == 0) return error_json("no common prompt prefix");
    if (n + 32 >= static_cast<size_t>(g.n_ctx)) {
        return error_json("Системный промпт и функции занимают весь контекст. Сократите их или увеличьте контекст.");
    }
    std::vector<llama_token> prefix(a.begin(), a.begin() + static_cast<long>(n));

    // Include file identity and backend/cache version, not merely the model description and size.
    uint64_t h = lab::hash_bytes(prefix.data(), prefix.size() * sizeof(llama_token), g.model_identity);
    const uint64_t params[] = {static_cast<uint64_t>(g.n_ctx), static_cast<uint64_t>(g.kv_q8)};
    h = lab::hash_bytes(params, sizeof params, h);
    char name[64];
    snprintf(name, sizeof name, "/prefix-v3-%016llx-%s.bin", static_cast<unsigned long long>(h), g.kv_q8 ? "kq8" : "f16");
    if (g.cache_dir != cache_dir) {
        g.recent_checked = false; g.recent_tokens.clear(); g.recent_info = {}; g.recent_receipt = {};
    }
    g.cache_dir = cache_dir;
    g.prefix = prefix;
    g.prefix_path = g.model_identity != 0 && !cache_dir.empty() ? cache_dir + name : "";

    // Already in memory (e.g. a chat ran after the last warmup): nothing to do.
    if (g.cached.size() >= prefix.size() && std::equal(prefix.begin(), prefix.end(), g.cached.begin())) {
        const bool verified = g.prefix_receipt.matches(g.prefix_path, cache_identity(), g.prefix.size());
        const auto verified_bytes = g.prefix_receipt.status.st_size;
        if (!g.prefix_path.empty()) utime(g.prefix_path.c_str(), nullptr);
        if (verified) g.prefix_receipt.remember(g.prefix_path, cache_identity(), g.prefix.size(), verified_bytes);
        char buf[128];
        snprintf(buf, sizeof buf, "{\"ok\":true,\"restored\":\"memory\",\"prefix_tokens\":%zu,\"ms\":%.1f}", n, ms_since(t0));
        return with_cache_status(buf);
    }

    if (restore_prefix()) {
        char buf[128];
        snprintf(buf, sizeof buf, "{\"ok\":true,\"restored\":\"disk\",\"prefix_tokens\":%zu,\"ms\":%.1f}", n, ms_since(t0));
        g.snapshot_dirty = false;
        return with_cache_status(buf);
    }

    const size_t reused = lab::retain_prefix(g.cached, prefix,
        [](size_t keep) { return llama_memory_seq_rm(llama_get_memory(g.ctx), 0, static_cast<llama_pos>(keep), -1); },
        [] { clear_cache(); });
    const int chunk = lab::prompt_batch;
    ProgressLog logging{"warmup"};
    listener.progress(static_cast<int>(reused), static_cast<int>(n));
    for (size_t i = reused; i < n; i += chunk) {
        if (should_abort()) return error_json(g_timed_out ? "prompt warmup timed out" : "cancelled");
        const int m = static_cast<int>(std::min<size_t>(chunk, n - i));
        update_cpu_capacity();
        const int decoded = llama_decode(g.ctx, llama_batch_get_one(prefix.data() + i, m));
        if (decoded != 0) {
            recover_decode_error(decoded);
            if (should_abort()) return error_json(g_timed_out ? "prompt warmup timed out" : "cancelled");
            return error_json("decode failed while computing the prompt prefix");
        }
        progress();
        g.cached.insert(g.cached.end(), prefix.begin() + static_cast<long>(i), prefix.begin() + static_cast<long>(i + m));
        logging.update(i + m, n);
        listener.progress(static_cast<int>(i + m), static_cast<int>(n));
    }
    const double compute_ms = ms_since(t0);
    const size_t saved = save_prefix();
    g.snapshot_dirty = false;
    LOGI("warmup: %zu prefix tokens computed in %.0f ms, saved %zu bytes", n, compute_ms, saved);
    char buf[160];
    snprintf(buf, sizeof buf, "{\"ok\":true,\"restored\":\"none\",\"prefix_tokens\":%zu,\"ms\":%.1f,\"saved_bytes\":%zu}", n,
             compute_ms, saved);
    return with_cache_status(buf);
} catch (const std::exception & e) {
    clear_cache();
    return error_json(e.what());
}

// messages: OpenAI-style JSON array; tools: OpenAI-style JSON array (may be empty).
// listener: onProgress(int done, int total) while the prompt is read, onDelta(byte[] utf8) per generated token
// (raw text; a piece may end inside a UTF-8 character, the receiver accumulates bytes).
// Returns {"ok":true, "content", "reasoning", "tool_calls", "metrics":{...}, "stop":"eog|max|cancel"} or an error.
static std::string chat_model(const std::string & messages_json, const std::string & tools,
                              bool enable_thinking, int max_tokens, const InferenceCallbacks & listener) try {
    if (!g.ctx) return error_json("no model loaded");
    if (should_abort()) return aborted_json();
    progress();
    const auto t_start = clk::now();


    const llama_vocab * vocab = llama_model_get_vocab(g.model);

    // 1. Render the prompt with the model's template and set up the parser.
    common_chat_session      session;
    std::vector<llama_token> toks;
    std::string              err;
    auto messages = common_json::parse(messages_json);
    const auto fingerprints = lab::history_fingerprints(messages);
    std::vector<size_t> turn_starts;
    for (size_t i = 0; i < messages.size(); ++i) if (messages[i].value("role", "") == "user") turn_starts.push_back(i);
    inspect_recent();
    if (!lab::matches_window(g.window, fingerprints)) {
        const lab::HistoryWindow recent_window{static_cast<size_t>(g.recent_info.dropped_turns),
            static_cast<size_t>(g.recent_info.prefix_messages), g.recent_info.prefix_hash};
        g.window = lab::matches_window(recent_window, fingerprints) ? recent_window : lab::HistoryWindow{};
    }
    int dropped_turns = 0;
    if (lab::matches_window(g.window, fingerprints) && g.window.dropped_turns < turn_starts.size()) {
        for (size_t i = 0; i < g.window.dropped_turns; ++i) {
            if (!lab::drop_oldest_turn(messages)) break;
            ++dropped_turns;
        }
    }
    // Count actual template tokens, including tools. Remove only entire old user turns, so a tool result
    // never loses its assistant call. The latest user turn and all its tool exchanges are retained.
    const int reserve = std::min<int>(max_tokens, std::min(512, g.n_ctx / 4));
    bool trimming = false;
    for (;;) {
        if (should_abort()) return aborted_json();
        if (!render(messages.dump(), tools, enable_thinking, session, toks, err)) return error_json(err);
        if (toks.empty()) return error_json("chat template produced an empty prompt");
        if (toks.size() <= lab::prompt_window_limit(g.n_ctx, reserve, trimming)) break;
        if (!lab::drop_oldest_turn(messages)) break;
        trimming = true;
        ++dropped_turns;
    }
    if (dropped_turns > 0 && static_cast<size_t>(dropped_turns) < turn_starts.size()) {
        const size_t boundary = turn_starts[dropped_turns] + 1;
        g.window = {static_cast<size_t>(dropped_turns), boundary, fingerprints[boundary - 1]};
    } else g.window = {};
    // The answer may take what is left of the context, up to max_tokens.
    const int room = g.n_ctx - static_cast<int>(toks.size()) - 1;
    if (room < 32) {
        char b[256];
        snprintf(b, sizeof b, "Запрос слишком длинный: %zu из %d токенов. Сократите сообщение/функции или увеличьте контекст.", toks.size(), g.n_ctx);
        return error_json(b);
    }
    max_tokens = std::min<int>(max_tokens, room);

    // 2. Keep the KV entries of the common prefix, compute the rest in chunks (progress per chunk).
    restore_recent_if_better(toks);
    size_t n_keep = lab::retain_prefix(g.cached, toks,
        [](size_t keep) { return llama_memory_seq_rm(llama_get_memory(g.ctx), 0, static_cast<llama_pos>(keep), -1); },
        [] { LOGI("cache rollback rejected; attempting saved prefix"); clear_cache(); });
    if (n_keep == 0) {
        n_keep = lab::restore_matching_prefix(g.cached, toks, g.prefix,
            [] { return restore_prefix(); }, [] { clear_cache(); });
    }

    const int  total     = static_cast<int>(toks.size() - n_keep);
    const int  chunk     = lab::prompt_batch;
    const auto t_prompt0 = clk::now();
    ProgressLog prompt_log{"prompt"};
    const bool rebuild_checkpoint = n_keep < g.prefix.size() && lab::usable_checkpoint(g.prefix, toks);
    listener.progress(0, total);
    for (size_t i = n_keep; i < toks.size();) {
        if (should_abort()) return aborted_json();
        // A cancelled warmup or evicted/corrupt snapshot may leave only part of the prefix. Stop
        // exactly at its boundary once, so this request repairs the checkpoint for later chats.
        const size_t boundary = rebuild_checkpoint && i < g.prefix.size() ? g.prefix.size() : toks.size();
        const int n = static_cast<int>(std::min<size_t>(chunk, boundary - i));
        update_cpu_capacity();
        const int decoded = llama_decode(g.ctx, llama_batch_get_one(toks.data() + i, n));
        if (decoded != 0) {
            recover_decode_error(decoded);
            if (should_abort()) return aborted_json();
            return error_json("decode failed while reading the prompt");
        }
        progress();
        g.cached.insert(g.cached.end(), toks.begin() + static_cast<long>(i), toks.begin() + static_cast<long>(i + n));
        g.snapshot_dirty = true;
        i += n;
        if (rebuild_checkpoint && i == g.prefix.size()) save_prefix();
        prompt_log.update(i - n_keep, total);
        listener.progress(static_cast<int>(i - n_keep), total);
    }
    const double prompt_ms = ms_since(t_prompt0);

    // 3. Generate greedily; the chat session parses content and tool calls as the text grows.
    llama_sampler_reset(g.smpl);
    clk::time_point   t_first;
    int               n_gen = 0;
    std::string       text, stop = "eog";
    common_chat_input generated;
    double decode_ms = 0, sample_ms = 0, cb_ms = 0;  // where generation time goes
    ProgressLog generation_log{"generation"};
    for (;;) {
        if (should_abort()) { stop = abort_reason(); break; }
        auto t = clk::now();
        const llama_token tok = llama_sampler_sample(g.smpl, g.ctx, -1);
        sample_ms += ms_since(t);
        if (n_gen == 0) t_first = clk::now();
        if (llama_vocab_is_eog(vocab, tok)) break;
        const std::string piece = common_token_to_piece(vocab, tok, true);
        text += piece;
        generated.append(piece, tok);
        ++n_gen;
        // Raw bytes of the piece only; the answer is parsed once at the end.
        t = clk::now();
        listener.delta(piece);
        cb_ms += ms_since(t);
        bool hit_stop = false;
        for (const auto & s : session.additional_stops()) {
            if (!s.empty() && text.size() >= s.size() && text.compare(text.size() - s.size(), s.size(), s) == 0) {
                hit_stop = true;
            }
        }
        if (hit_stop) break;
        if (n_gen >= max_tokens) { stop = "max"; break; }
        llama_token one = tok;
        t = clk::now();
        update_cpu_capacity();
        const int decoded = llama_decode(g.ctx, llama_batch_get_one(&one, 1));
        if (decoded != 0) {
            recover_decode_error(decoded);
            stop = should_abort() ? abort_reason() : "error";
            break;
        }
        progress();
        decode_ms += ms_since(t);
        g.cached.push_back(tok);
        g.snapshot_dirty = true;
        generation_log.update(n_gen, max_tokens);
    }
    const double total_ms = ms_since(t_start);
    const double ttft_ms  = n_gen > 0 ? std::chrono::duration<double, std::milli>(t_first - t_start).count() : total_ms;
    const double gen_ms   = n_gen > 0 ? ms_since(t_first) : 0.0;

    std::string body;
    const auto  t_parse = clk::now();
    try {
        session.feed(generated);
        body = msg_json(session.finish());
    } catch (const std::exception & e) {
        LOGE("parse (final): %s", e.what());
        common_chat_msg m;
        m.content = text;
        body = msg_json(m);
    }
    const double parse_ms = ms_since(t_parse);
    if (stop == "max") {  // to tell a long answer from a loop
        LOGI("cut at %d tokens", n_gen);
    }
    char metrics[512];
    snprintf(metrics, sizeof metrics,
             ",\"ok\":true,\"stop\":\"%s\",\"dropped_turns\":%d,\"metrics\":{\"ttft_ms\":%.1f,\"prompt_cached\":%zu,\"prompt_new\":%d,"
             "\"prompt_ms\":%.1f,\"prompt_tps\":%.2f,\"gen_tokens\":%d,\"gen_tps\":%.2f,\"total_ms\":%.1f,"
             "\"n_ctx\":%d,\"kv_used\":%zu}}",
             stop.c_str(), dropped_turns, ttft_ms, n_keep, total, prompt_ms, prompt_ms > 0 ? total * 1000.0 / prompt_ms : 0.0, n_gen,
             (n_gen > 1 && gen_ms > 0) ? (n_gen - 1) * 1000.0 / gen_ms : 0.0, total_ms, g.n_ctx, g.cached.size());
    LOGI("chat: prompt %zu cached + %d new in %.0f ms, ttft %.0f ms, %d tokens in %.0f ms (%.2f tok/s; decode %.0f, "
         "sample %.0f, ui %.0f ms), parse %.1f ms, stop %s", n_keep, total, prompt_ms, ttft_ms, n_gen, gen_ms,
         (n_gen > 1 && gen_ms > 0) ? (n_gen - 1) * 1000.0 / gen_ms : 0.0, decode_ms, sample_ms, cb_ms, parse_ms,
         stop.c_str());
    return body + metrics;
} catch (const std::exception & e) {
    clear_cache();
    return error_json(e.what());
}

namespace {

InferenceCallbacks jni_callbacks(JNIEnv * env, jobject listener) {
    const auto cls = env->GetObjectClass(listener);
    const auto on_progress = env->GetMethodID(cls, "onProgress", "(II)V");
    const auto on_delta = env->GetMethodID(cls, "onDelta", "([B)V");
    return {
        [=](int done, int total) {
            if (env->ExceptionCheck()) { cancel_operation(); return; }
            env->CallVoidMethod(listener, on_progress, done, total);
            if (env->ExceptionCheck()) cancel_operation();
        },
        [=](const std::string & piece) {
            if (env->ExceptionCheck()) { cancel_operation(); return; }
            const auto bytes = to_bytes(env, piece);
            if (!bytes) { cancel_operation(); return; }
            env->CallVoidMethod(listener, on_delta, bytes);
            env->DeleteLocalRef(bytes);
            if (env->ExceptionCheck()) cancel_operation();
        },
    };
}

bool legacy_available(JNIEnv * env) {
#ifdef KOFFIENT_USE_CORE
    if (core_backend_owned) {
        const auto cls = env->FindClass("java/lang/IllegalStateException");
        if (cls) env->ThrowNew(cls, "The native backend is owned by a KoffientRuntime handle");
        return false;
    }
#else
    (void)env;
#endif
    return true;
}

} // namespace

// Retained as an explicit direct-GGUF baseline. Production SDK calls below use Rust's registry.
extern "C" JNIEXPORT jbyteArray JNICALL
Java_dev_koffient_lab_LlamaNative_load(JNIEnv * env, jobject, jbyteArray path, jint context, jint threads,
                                      jboolean kv_q8, jlong cpu_mask) {
    if (!legacy_available(env)) return nullptr;
    return to_bytes(env, load_model(from_bytes(env, path), context, threads, kv_q8, cpu_mask));
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_dev_koffient_lab_LlamaNative_warmup(JNIEnv * env, jobject, jbyteArray system, jbyteArray tools,
                                        jboolean thinking, jbyteArray cache_dir, jobject listener) {
    if (!legacy_available(env)) return nullptr;
    return to_bytes(env, warmup_model(from_bytes(env, system), from_bytes(env, tools), thinking,
                                     from_bytes(env, cache_dir), jni_callbacks(env, listener)));
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_dev_koffient_lab_LlamaNative_chat(JNIEnv * env, jobject, jbyteArray messages, jbyteArray tools,
                                      jboolean thinking, jint max_tokens, jobject listener) {
    if (!legacy_available(env)) return nullptr;
    return to_bytes(env, chat_model(from_bytes(env, messages), from_bytes(env, tools), thinking,
                                   max_tokens, jni_callbacks(env, listener)));
}

extern "C" JNIEXPORT void JNICALL
Java_dev_koffient_lab_LlamaNative_unload(JNIEnv * env, jobject) { if (legacy_available(env)) unload_model(); }
extern "C" JNIEXPORT void JNICALL
Java_dev_koffient_lab_LlamaNative_prepare(JNIEnv * env, jobject) { if (legacy_available(env)) prepare_operation(); }
extern "C" JNIEXPORT void JNICALL
Java_dev_koffient_lab_LlamaNative_cancel(JNIEnv * env, jobject) { if (legacy_available(env)) cancel_operation(); }

#ifdef KOFFIENT_USE_CORE
#include "core_bridge.h"
#endif
