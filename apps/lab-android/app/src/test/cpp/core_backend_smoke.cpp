// JNI -> Rust registry/validated fd -> real llama.cpp CPU integration.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include "../../main/cpp/lab_jni.cpp"

namespace {
void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}
struct Bytes : _jbyteArray { explicit Bytes(size_t count) : data(count) {} std::vector<jbyte> data; };
jbyteArray new_bytes(JNIEnv *, jsize count) { return new Bytes(count); }
jsize array_length(JNIEnv *, jarray array) { return static_cast<Bytes *>(array)->data.size(); }
void get_bytes(JNIEnv *, jbyteArray array, jsize offset, jsize count, jbyte * destination) {
    const auto & data = static_cast<Bytes *>(array)->data;
    require(offset >= 0 && count >= 0 && size_t(offset) + size_t(count) <= data.size(), "JNI read bounds");
    std::copy_n(data.data() + offset, count, destination);
}
void set_bytes(JNIEnv *, jbyteArray array, jsize offset, jsize count, const jbyte * source) {
    auto & data = static_cast<Bytes *>(array)->data;
    require(offset >= 0 && count >= 0 && size_t(offset) + size_t(count) <= data.size(), "JNI write bounds");
    std::copy_n(source, count, data.data() + offset);
}
void delete_ref(JNIEnv *, jobject value) { delete static_cast<Bytes *>(value); }
jclass object_class(JNIEnv *, jobject) { static _jclass type; return &type; }
jclass find_class(JNIEnv * env, const char *) { return object_class(env, nullptr); }
std::string exception;
jint throw_new(JNIEnv *, jclass, const char * message) { exception = message; return 0; }
jboolean exception_check(JNIEnv *) { return !exception.empty(); }
jmethodID method_id(JNIEnv *, jclass, const char * name, const char *) {
    return reinterpret_cast<jmethodID>(std::string(name) == "onDelta" ? 2 : 1);
}
size_t progress_count = 0, delta_count = 0;
uint64_t running_handle = 0;
bool tested_busy = false, cancel_on_delta = false;
void void_method(JNIEnv * env, jobject, jmethodID method, va_list) {
    if (method == reinterpret_cast<jmethodID>(1)) ++progress_count;
    else {
        ++delta_count;
        if (!tested_busy) {
            require(koff_core_prepare(running_handle) == KOFF_BUSY, "prepare accepted a busy runtime");
            require(koff_core_unload(running_handle) == KOFF_BUSY, "unload accepted a busy runtime");
            require(koff_core_close(running_handle) == KOFF_BUSY, "close accepted a busy runtime");
            Java_dev_koffient_sdk_NativeBridge_close(env, nullptr, running_handle);
            require(!exception.empty(), "JNI close did not throw on busy runtime");
            exception.clear();
            tested_busy = true;
        }
        if (cancel_on_delta) Java_dev_koffient_sdk_NativeBridge_cancel(env, nullptr, running_handle);
    }
}
JNIEnv make_env() {
    static JNINativeInterface functions {};
    functions.NewByteArray = new_bytes; functions.GetArrayLength = array_length;
    functions.GetByteArrayRegion = get_bytes; functions.SetByteArrayRegion = set_bytes;
    functions.DeleteLocalRef = delete_ref; functions.GetObjectClass = object_class;
    functions.GetMethodID = method_id; functions.CallVoidMethodV = void_method;
    functions.ExceptionCheck = exception_check; functions.FindClass = find_class; functions.ThrowNew = throw_new;
    JNIEnv env {}; env.functions = &functions; return env;
}
common_json result(JNIEnv & env, jbyteArray value, bool ok = true) {
    require(value && exception.empty(), "unexpected JNI exception");
    const auto text = from_bytes(&env, value); env.DeleteLocalRef(value);
    const auto parsed = common_json::parse(text);
    require(parsed.value("ok", false) == ok, text.c_str());
    return parsed;
}
size_t fd_count() {
    return std::distance(std::filesystem::directory_iterator("/proc/self/fd"), std::filesystem::directory_iterator());
}
}

int main(int argc, char ** argv) try {
    // Model-free edge cases run both on their own and before the real integration smoke.
    common_chat_msg partial;
    partial.content = "prefix " + std::string("\xF0\x9F", 2);
    const auto serialized = msg_json(partial) + ",\"ok\":true,\"stop\":\"max\",\"metrics\":{\"gen_tokens\":7}}";
    CoreResult captured;
    require(backend_result(serialized, capture_core_result, &captured) == KOFF_OK,
        "Core discarded a partial UTF8 answer");
    const auto retained = common_json::parse(captured.bytes);
    require(retained.value("content", "") == "prefix \xEF\xBF\xBD" &&
        retained["metrics"]["gen_tokens"].get<int>() == 7, "Core lost content/metrics on partial Unicode");
    prepare_operation();
    g_started = now_ms() - 180000;
    g_last_progress = g_started.load();
    const auto late_entry = common_json::parse(load_model("/nonexistent/koffient-smoke.gguf", 512, 1, true, 0));
    require(late_entry.value("error", "").find("cannot load") == 0 && !g_timed_out,
        "completed Core validation was treated as a stalled backend load");
    prepare_operation(); g_started = now_ms() - 16 * 60 * 1000;
    require(common_json::parse(load_model("", 512, 1, true, 0)).value("error", "") == "model loading timed out",
        "load progress bypassed the overall deadline");
    prepare_operation(); cancel_operation();
    require(common_json::parse(load_model("", 512, 1, true, 0)).value("error", "") == "cancelled",
        "load progress cleared explicit cancellation");
    prepare_operation();
    if (argc == 2 && std::string(argv[1]) == "--edge-only") {
        std::cout << "{\"ok\":true,\"partial_utf8\":true,\"load_deadlines\":true}\n";
        return 0;
    }
    require(argc == 5, "Usage: core_backend_smoke <model.gguf> <model.koff> <temporary-cache-directory> <tools.json>");
    std::filesystem::create_directories(argv[3]);
    std::ifstream tools_file(argv[4]);
    require(tools_file.good(), "tools file missing");
    const std::string tools((std::istreambuf_iterator<char>(tools_file)), {});
    const std::string system = "You are an assistant inside a mobile app. Call a function only when it is needed; otherwise answer in plain text.";
    auto env = make_env(); _jobject listener;
    auto jtools = to_bytes(&env, tools), jsystem = to_bytes(&env, system), jcache = to_bytes(&env, argv[3]);
    const auto messages = common_json::array({common_json{{"role", "system"}, {"content", system}},
        common_json{{"role", "user"}, {"content", "Write a long story about a lighthouse keeper."}}});
    auto jmessages = to_bytes(&env, messages.dump());
    const size_t initial_fds = fd_count();
    const auto handle = Java_dev_koffient_sdk_NativeBridge_create(&env, nullptr);
    require(handle && exception.empty(), "create failed"); running_handle = handle;
    require(Java_dev_koffient_sdk_NativeBridge_create(&env, nullptr) == 0 && !exception.empty(), "second runtime not rejected");
    exception.clear();
    Java_dev_koffient_lab_LlamaNative_prepare(&env, nullptr);
    require(!exception.empty(), "legacy JNI bypassed Core ownership"); exception.clear();
    common_json summaries = common_json::array();
    for (int model_index = 1; model_index <= 2; ++model_index) {
        auto jpath = to_bytes(&env, argv[model_index]);
        Java_dev_koffient_sdk_NativeBridge_prepare(&env, nullptr, handle);
        const auto loaded = result(env, Java_dev_koffient_sdk_NativeBridge_load(&env, nullptr, handle, jpath, 4096, 4, true, 0));
        require(g.model && g.ctx, "Core load did not invoke actual backend");
        Java_dev_koffient_sdk_NativeBridge_prepare(&env, nullptr, handle);
        const auto warmed = result(env, Java_dev_koffient_sdk_NativeBridge_warmup(&env, nullptr, handle, jsystem, jtools, false, jcache, &listener));
        Java_dev_koffient_sdk_NativeBridge_prepare(&env, nullptr, handle);
        cancel_on_delta = model_index == 2;
        const auto output = result(env, Java_dev_koffient_sdk_NativeBridge_chat(&env, nullptr, handle, jmessages, jtools, false, 16, &listener));
        require(output["metrics"]["gen_tokens"].get<size_t>() > 0, "Core chat produced no tokens");
        require(output["metrics"]["prompt_cached"].get<size_t>() >= warmed["prefix_tokens"].get<size_t>(), "Core chat lost warm prefix");
        require(output.value("content", "").find("<think>") == std::string::npos, "Qwen thinking prefill leaked");
        if (cancel_on_delta) require(output.value("stop", "") == "cancel", "concurrent cancel not propagated");
        cancel_on_delta = false;
        summaries.push_back(common_json{{"load", loaded}, {"warmup", warmed}, {"chat", output}});
        // An early cancelled replacement must free the previous heavyweight native state.
        Java_dev_koffient_sdk_NativeBridge_cancel(&env, nullptr, handle);
        const auto cancelled = result(env, Java_dev_koffient_sdk_NativeBridge_load(&env, nullptr, handle, jpath, 4096, 4, true, 0), false);
        require(cancelled.value("error", "") == "cancelled" && !g.model && !g.ctx, "cancelled replacement retained old model");
        env.DeleteLocalRef(jpath);
    }
    Java_dev_koffient_sdk_NativeBridge_prepare(&env, nullptr, handle);
    const auto malformed_path = std::string(argv[3]) + "/invalid.koff";
    { std::ofstream invalid(malformed_path); invalid << "invalid"; }
    auto jbad = to_bytes(&env, malformed_path);
    result(env, Java_dev_koffient_sdk_NativeBridge_load(&env, nullptr, handle, jbad, 4096, 4, true, 0), false);
    env.DeleteLocalRef(jbad); std::filesystem::remove(malformed_path);
    require(!g.model && !g.ctx, "invalid model retained backend state");
    Java_dev_koffient_sdk_NativeBridge_unload(&env, nullptr, handle);
    Java_dev_koffient_sdk_NativeBridge_close(&env, nullptr, handle);
    require(exception.empty() && !core_backend_owned, "close failed to release native owner");
    Java_dev_koffient_sdk_NativeBridge_cancel(&env, nullptr, handle);
    require(exception.empty(), "cancel closed runtime must be no-op");
    Java_dev_koffient_sdk_NativeBridge_prepare(&env, nullptr, handle);
    require(!exception.empty(), "stale JNI handle accepted"); exception.clear();
    require(koff_core_close(handle) == KOFF_INVALID, "double close accepted");
    const auto replacement = Java_dev_koffient_sdk_NativeBridge_create(&env, nullptr);
    require(replacement && replacement != handle, "new runtime did not receive a fresh registry ID");
    Java_dev_koffient_sdk_NativeBridge_close(&env, nullptr, replacement);
    require(fd_count() == initial_fds, "model descriptor leak");
    require(progress_count && delta_count && tested_busy, "callbacks were not exercised");
    for (auto bytes : {jtools, jsystem, jcache, jmessages}) env.DeleteLocalRef(bytes);
    std::cout << common_json{{"ok", true}, {"path", "JNI -> Rust Core -> borrowed fd -> llama.cpp CPU"},
        {"progress_callbacks", progress_count}, {"delta_callbacks", delta_count}, {"models", summaries}}.dump(2) << '\n';
    return 0;
} catch (const std::exception & e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    free_all();
    return 1;
}
