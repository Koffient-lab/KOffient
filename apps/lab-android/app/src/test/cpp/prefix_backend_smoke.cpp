// CPU integration test of the actual production bridge. Host policy tests remain model-free.
// Usage: prefix_backend_smoke <model.gguf> <temporary-cache-directory> <tools.json>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <iterator>

#include "../../main/cpp/lab_jni.cpp"

namespace {

struct Bytes : _jbyteArray {
    explicit Bytes(size_t count) : data(count) {}
    std::vector<jbyte> data;
};

jbyteArray new_bytes(JNIEnv *, jsize count) { return new Bytes(count); }
jsize array_length(JNIEnv *, jarray array) { return static_cast<Bytes *>(array)->data.size(); }
void get_bytes(JNIEnv *, jbyteArray array, jsize offset, jsize count, jbyte * destination) {
    const auto & data = static_cast<Bytes *>(array)->data;
    if (offset < 0 || count < 0 || static_cast<size_t>(offset + count) > data.size()) throw std::out_of_range("JNI read");
    std::copy_n(data.data() + offset, count, destination);
}
void set_bytes(JNIEnv *, jbyteArray array, jsize offset, jsize count, const jbyte * source) {
    auto & data = static_cast<Bytes *>(array)->data;
    if (offset < 0 || count < 0 || static_cast<size_t>(offset + count) > data.size()) throw std::out_of_range("JNI write");
    std::copy_n(source, count, data.data() + offset);
}
void delete_ref(JNIEnv *, jobject value) { delete static_cast<Bytes *>(value); }
jclass object_class(JNIEnv *, jobject) { static _jclass type; return &type; }
jboolean exception_check(JNIEnv *) { return false; }
int cancel_at_delta = 0, deltas = 0, graph_checks = 0;
bool abort_armed = false, aborted_inside_graph = false;
std::string state_probe_path;
uint64_t before_abort_state = 0;
uint64_t native_state_fingerprint() {
    const size_t bytes = llama_state_seq_save_file(g.ctx, state_probe_path.c_str(), 0, g.cached.data(), g.cached.size());
    FILE * file = fopen(state_probe_path.c_str(), "rb");
    uint64_t hash = 0;
    if (!bytes || !file || !lab::hash_file(file, bytes, hash)) throw std::runtime_error("state fingerprint failed");
    fclose(file);
    remove(state_probe_path.c_str());
    return hash;
}
uint64_t checkpoint_fingerprint(const std::string & path) {
    FILE * file = fopen(path.c_str(), "rb");
    uint64_t hash = 0;
    const bool ok = file && lab::hash_file(file, std::filesystem::file_size(path), hash);
    if (file) fclose(file);
    if (!ok) throw std::runtime_error("checkpoint fingerprint failed");
    return hash;
}
jmethodID method_id(JNIEnv *, jclass, const char * name, const char *) {
    return reinterpret_cast<jmethodID>(std::string(name) == "onDelta" ? 2 : 1);
}
void void_method(JNIEnv *, jobject, jmethodID method, va_list) {
    if (method == reinterpret_cast<jmethodID>(2) && ++deltas == cancel_at_delta) {
        before_abort_state = native_state_fingerprint();
        abort_armed = true;
    }
}
bool controlled_abort(void *) {
    if (abort_armed && ++graph_checks >= 10) { g_cancel = true; aborted_inside_graph = true; }
    return should_abort();
}

JNIEnv make_env() {
    static JNINativeInterface functions {};
    functions.NewByteArray = new_bytes;
    functions.GetArrayLength = array_length;
    functions.GetByteArrayRegion = get_bytes;
    functions.SetByteArrayRegion = set_bytes;
    functions.DeleteLocalRef = delete_ref;
    functions.GetObjectClass = object_class;
    functions.GetMethodID = method_id;
    functions.CallVoidMethodV = void_method;
    functions.ExceptionCheck = exception_check;
    JNIEnv env {};
    env.functions = &functions;
    return env;
}

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

common_json result(JNIEnv & env, jbyteArray value) {
    const auto text = from_bytes(&env, value);
    env.DeleteLocalRef(value);
    const auto parsed = common_json::parse(text);
    require(parsed.value("ok", false), text.c_str());
    return parsed;
}

} // namespace

int main(int argc, char ** argv) try {
    if (argc != 4 && argc != 5) throw std::runtime_error("Usage: prefix_backend_smoke <model.gguf> <temporary-cache-directory> <tools.json> [f16|--recent-policy|--recent-ancestor]");
    const bool recent_policy = argc == 5 && std::string(argv[4]) == "--recent-policy";
    const bool recent_ancestor = argc == 5 && std::string(argv[4]) == "--recent-ancestor";
    const bool kv_q8 = argc != 5 || std::string(argv[4]) != "f16";
    std::filesystem::create_directories(argv[2]);
    state_probe_path = std::string(argv[2]) + "-state-probe.bin";
    std::ifstream tools_file(argv[3]);
    require(tools_file.good(), "tools file missing");
    const std::string tools((std::istreambuf_iterator<char>(tools_file)), std::istreambuf_iterator<char>());
    const std::string system = std::string("You are an assistant inside a mobile app. Call a function only when it is needed; otherwise answer in plain text.") +
        (recent_policy || recent_ancestor ? "\n\nToday is Friday, 11 December 2026." : "");
    auto env = make_env();
    _jobject listener;
    auto jmodel = to_bytes(&env, argv[1]);
    auto jcache = to_bytes(&env, argv[2]);
    auto jsystem = to_bytes(&env, system);
    auto jtools = to_bytes(&env, tools);
    const auto prepare = [&] { Java_dev_koffient_lab_LlamaNative_prepare(&env, nullptr); };
    const auto load = [&] {
        prepare();
        result(env, Java_dev_koffient_lab_LlamaNative_load(&env, nullptr, jmodel, 4096, 4, kv_q8, 0));
    };
    const auto warm = [&] {
        prepare();
        return result(env, Java_dev_koffient_lab_LlamaNative_warmup(&env, nullptr, jsystem, jtools, false, jcache, &listener));
    };
    const auto chat = [&](const char * question) {
        const auto messages = common_json::array({
            common_json{{"role", "system"}, {"content", system}},
            common_json{{"role", "user"}, {"content", question}},
        });
        const auto input = to_bytes(&env, messages.dump());
        prepare();
        const auto output = result(env, Java_dev_koffient_lab_LlamaNative_chat(&env, nullptr, input, jtools, false, 16, &listener));
        env.DeleteLocalRef(input);
        require(output.value("stop", "") != "error" && output.value("stop", "") != "timeout", "chat failed");
        require(output["metrics"]["gen_tokens"].get<int>() > 0, "chat produced no tokens");
        return output;
    };

    load();
    {
        common_chat_session parser;
        std::vector<llama_token> prompt;
        std::string error;
        require(render("[{\"role\":\"user\",\"content\":\"Explain a tag.\"}]", "[]", false, parser, prompt, error), "parser fixture failed");
        const auto quoted = parser.finish(common_chat_input("The quoted tag is <think>literal</think>."));
        require(quoted.content.find("<think>literal</think>") != std::string::npos, "parser removed a quoted content tag");
    }
    const auto first_warmup = warm();
    const size_t prefix_tokens = first_warmup["prefix_tokens"].get<size_t>();
    require(prefix_tokens > 0 && !g.prefix_path.empty(), "warmup must have a reusable prefix");
    require(std::filesystem::file_size(g.prefix_path) <= lab::max_prefix_file_bytes, "checkpoint budget exceeded");
    if (recent_ancestor) {
        require(prefix_tokens == 1233, "ancestor fixture must use the dated stock-tools prefix");
        const auto run = [&](const common_json & messages) {
            prepare();
            const auto input = to_bytes(&env, messages.dump());
            auto answer = result(env, Java_dev_koffient_lab_LlamaNative_chat(&env, nullptr, input, jtools, false, 16, &listener));
            env.DeleteLocalRef(input);
            require(answer["metrics"]["gen_tokens"].get<int>() > 0, "ancestor fixture did not generate");
            return answer;
        };
        std::string question = "Remember the code ORION. ";
        for (int i = 0; i < 235; ++i) question += "amber ";
        question += "Reply exactly OK.";
        auto history = common_json::array({common_json{{"role", "system"}, {"content", system}},
            common_json{{"role", "user"}, {"content", question}}});
        const auto first = run(history);
        require(first.value("stop", "") == "eog", "ancestor fixture requires a completed reply");
        const auto ancestor_tokens = g.cached;
        require(ancestor_tokens.size() - prefix_tokens > lab::prompt_batch, "ancestor fixture must have a meaningful long tail");
        const auto recent_path = std::string(argv[2]) + "/recent-v1.bin";
        save_recent();
        require(g.recent_tokens == ancestor_tokens && g.recent_info.tokens == ancestor_tokens.size() &&
                g.recent_receipt.matches(recent_path, cache_identity(), ancestor_tokens.size()) &&
                g.recent_info.state_bytes + lab::checkpoint_trailer_bytes == std::filesystem::file_size(recent_path),
            "successful save did not update ancestor tokens, metadata and receipt together");
        const auto saved_bytes = std::filesystem::file_size(recent_path);
        const auto saved_hash = checkpoint_fingerprint(recent_path);
        const auto saved_receipt = g.recent_receipt;
        g.snapshot_dirty = true; // same live transcript can be regenerated without adding tokens
        save_recent();
        require(!g.snapshot_dirty && saved_receipt.matches(recent_path, saved_receipt.identity, ancestor_tokens.size()) &&
                checkpoint_fingerprint(recent_path) == saved_hash,
            "dirty exact ancestor was rewritten instead of retained");
        Java_dev_koffient_lab_LlamaNative_unload(&env, nullptr);
        require(g.recent_receipt.path.empty(), "unload retained a receipt across model lifetimes");
        load(); warm(); inspect_recent();
        require(g.recent_receipt.path.empty(), "metadata inspection alone must not create a restored-state receipt");
        history.push_back(common_json{{"role", "assistant"}, {"content", first.value("content", "")}});
        history.push_back(common_json{{"role", "user"}, {"content", "What is my code? Reply with the code only."}});
        common_chat_session parser;
        std::vector<llama_token> rendered;
        std::string error;
        require(render(history.dump(), tools, false, parser, rendered, error), "ancestor follow-up render failed");
        restore_recent_if_better(rendered);
        require(g.cached == ancestor_tokens &&
                g.recent_receipt.matches(recent_path, cache_identity(), ancestor_tokens.size()),
            "complete ancestor could not be restored for the short follow-up");
        const auto restored_receipt = g.recent_receipt; // after restore's intentional utime
        const auto followup = run(history);
        const auto first_tail = g.cached.size() - ancestor_tokens.size();
        require(followup.value("content", "").find("ORION") != std::string::npos &&
                first_tail > 0 && first_tail <= lab::prompt_batch &&
                std::equal(ancestor_tokens.begin(), ancestor_tokens.end(), g.cached.begin()),
            "short follow-up must extend the complete saved ancestor by at most one batch");
        Java_dev_koffient_lab_LlamaNative_unload(&env, nullptr);
        require(restored_receipt.matches(recent_path, restored_receipt.identity, ancestor_tokens.size()) &&
                checkpoint_fingerprint(recent_path) == saved_hash && std::filesystem::file_size(recent_path) == saved_bytes,
            "ancestor retention changed file bytes, size, inode or timestamps");
        load(); warm();
        history.push_back(common_json{{"role", "assistant"}, {"content", followup.value("content", "")}});
        history.push_back(common_json{{"role", "user"}, {"content", "Repeat my code only."}});
        const auto resumed = run(history);
        require(resumed["metrics"]["prompt_cached"].get<size_t>() == ancestor_tokens.size() &&
                resumed["metrics"]["prompt_new"].get<size_t>() <= first_tail + lab::prompt_batch &&
                resumed.value("content", "").find("ORION") != std::string::npos,
            "resume did not restore the retained ancestor and reconstruct the full short history");
        const auto second_tail = g.cached.size() - ancestor_tokens.size();
        require(second_tail > first_tail && second_tail <= lab::prompt_batch, "second continuation must accumulate under the same bound");
        const auto second_receipt = g.recent_receipt;
        require(g.snapshot_dirty, "generated continuation must be dirty before retention");
        save_recent();
        require(!g.snapshot_dirty && second_receipt.matches(recent_path, second_receipt.identity, ancestor_tokens.size()) &&
                checkpoint_fingerprint(recent_path) == saved_hash,
            "a second short continuation rewrote the same ancestor");
        // Every new step is smaller than one batch. Only the sum from the durable ancestor
        // crosses the limit, so a mistaken last-step threshold cannot pass this sequence.
        auto last_answer = resumed;
        size_t previous_tokens = g.cached.size(), updated_tokens = 0, retained_rounds = 0;
        common_json cumulative_rounds = common_json::array();
        for (int round = 0; round < 4 && updated_tokens == 0; ++round) {
            Java_dev_koffient_lab_LlamaNative_unload(&env, nullptr);
            load(); warm();
            history.push_back(common_json{{"role", "assistant"}, {"content", last_answer.value("content", "")}});
            std::string short_step = "Remember these filler words: ";
            for (int i = 0; i < 40; ++i) short_step += "amber ";
            short_step += "Now repeat my code only.";
            history.push_back(common_json{{"role", "user"}, {"content", short_step}});
            last_answer = run(history);
            const auto current_tokens = g.cached.size();
            require(current_tokens > previous_tokens && current_tokens - previous_tokens < lab::prompt_batch &&
                    last_answer.value("stop", "") == "eog" && last_answer.value("content", "").find("ORION") != std::string::npos,
                "each continuation must be complete, preserve history and add fewer than 128 tokens");
            const auto cumulative = current_tokens - ancestor_tokens.size();
            const auto prompt_new = last_answer["metrics"]["prompt_new"].get<size_t>();
            require(last_answer["metrics"]["prompt_cached"].get<size_t>() == ancestor_tokens.size() &&
                    prompt_new <= previous_tokens - ancestor_tokens.size() + lab::prompt_batch && prompt_new <= cumulative,
                "reload must reuse the durable ancestor and prefill only the accumulated tail");
            const auto round_receipt = g.recent_receipt; // after this restore's LRU touch
            require(round_receipt.matches(recent_path, round_receipt.identity, ancestor_tokens.size()) && g.snapshot_dirty,
                "each round requires a verified ancestor receipt and dirty live state");
            save_recent();
            require(!g.snapshot_dirty, "retention/save did not succeed; unchanged file alone is insufficient");
            lab::CheckpointInfo round_info;
            require(lab::inspect_checkpoint(recent_path, lab::max_recent_file_bytes, round_info), "round checkpoint failed integrity");
            if (cumulative <= lab::prompt_batch) {
                require(round_info.tokens == ancestor_tokens.size() &&
                        round_receipt.matches(recent_path, round_receipt.identity, ancestor_tokens.size()) &&
                        checkpoint_fingerprint(recent_path) == saved_hash,
                    "subthreshold cumulative continuation changed the durable ancestor");
                ++retained_rounds;
            } else {
                require(round_info.tokens == current_tokens && checkpoint_fingerprint(recent_path) != saved_hash &&
                        !round_receipt.matches(recent_path, round_receipt.identity, ancestor_tokens.size()),
                    "sum of short steps crossed 128 without replacing the durable ancestor");
                updated_tokens = current_tokens;
            }
            cumulative_rounds.push_back(common_json{{"step_tokens", current_tokens - previous_tokens},
                {"cumulative_tail_tokens", cumulative}, {"prompt_cached", ancestor_tokens.size()},
                {"prompt_new", prompt_new}, {"retained", cumulative <= lab::prompt_batch}, {"dirty_reset", true}});
            previous_tokens = current_tokens;
        }
        require(retained_rounds > 0 && updated_tokens > ancestor_tokens.size() + lab::prompt_batch,
            "short-step sequence must both retain and cross the cumulative threshold across reloads");
        Java_dev_koffient_lab_LlamaNative_unload(&env, nullptr);
        lab::CheckpointInfo updated;
        require(lab::inspect_checkpoint(recent_path, lab::max_recent_file_bytes, updated) &&
                updated.tokens == updated_tokens && checkpoint_fingerprint(recent_path) != saved_hash &&
                !second_receipt.matches(recent_path, second_receipt.identity, ancestor_tokens.size()),
            "cumulative tail beyond 128 did not replace the old ancestor with a valid checkpoint");
        std::cout << common_json{{"result", "PASS"}, {"mode", "recent-ancestor"}, {"model", argv[1]},
            {"prefix_tokens", prefix_tokens}, {"ancestor_tokens", ancestor_tokens.size()}, {"ancestor_bytes", saved_bytes},
            {"first_tail_tokens", first_tail}, {"second_cumulative_tail_tokens", second_tail},
            {"zero_tail_dirty_retained", true},
            {"ancestor_file_unchanged", true}, {"resume", resumed}, {"updated_tokens", updated_tokens},
            {"updated_cumulative_tail_tokens", updated_tokens - ancestor_tokens.size()},
            {"updated_recent_bytes", updated.state_bytes + lab::checkpoint_trailer_bytes},
            {"cumulative_update_verified", true}, {"cumulative_short_steps", cumulative_rounds}}.dump(2) << '\n';
        return 0;
    }
    if (recent_policy) {
        require(prefix_tokens == 1233, "stock Granite dated six-tool fixture must have 1233 prefix tokens");
        const auto run = [&](const common_json & messages) {
            prepare();
            const auto input = to_bytes(&env, messages.dump());
            auto answer = result(env, Java_dev_koffient_lab_LlamaNative_chat(&env, nullptr, input, jtools, false, 16, &listener));
            env.DeleteLocalRef(input);
            require(answer["metrics"]["gen_tokens"].get<int>() > 0, "policy fixture did not generate");
            return answer;
        };
        auto history = common_json::array({common_json{{"role", "system"}, {"content", system}},
            common_json{{"role", "user"}, {"content", "My code is ORION. What is 2+2? Reply with only the digit."}}});
        const auto first = run(history);
        const auto tail = g.cached.size() - g.prefix.size();
        require(tail > 0 && tail <= lab::prompt_batch, "fixture must have a short tail");
        // Establish a deterministic old timestamp on the already validated, unchanged payload,
        // then verify it again. The real memory-warmup utime must refresh the receipt, even on
        // filesystems whose timestamps otherwise share one clock tick with the preceding save.
        const timespec old_times[2] = {{0, UTIME_OMIT}, {1, 0}};
        require(utimensat(AT_FDCWD, g.prefix_path.c_str(), old_times, 0) == 0, "cannot set old prefix fixture timestamp");
        lab::CheckpointInfo verified_prefix;
        require(lab::inspect_checkpoint(g.prefix_path, lab::max_prefix_file_bytes, verified_prefix), "timestamp-only fixture damaged prefix");
        g.prefix_receipt.remember(g.prefix_path, cache_identity(), g.prefix.size(),
            verified_prefix.state_bytes + lab::checkpoint_trailer_bytes);
        const auto before_memory_warm = g.prefix_receipt;
        const auto live_short_tokens = g.cached;
        require(warm().value("restored", "") == "memory", "repeat warmup must use live memory");
        require(g.cached == live_short_tokens && g.prefix_receipt.matches(g.prefix_path, cache_identity(), g.prefix.size()) &&
                !before_memory_warm.matches(g.prefix_path, cache_identity(), g.prefix.size()),
            "memory warmup must refresh the changed receipt without losing live chat tokens");
        const auto receipt = g.prefix_receipt;
        const auto recent_path = std::string(argv[2]) + "/recent-v1.bin";
        // A pre-existing valid recent must be removed, not silently reused after skipping a new write.
        require(save_checkpoint(recent_path, g.cached, {2, cache_identity(), g.cached.size()}, lab::max_recent_file_bytes) > 0,
            "could not seed stale recent fixture");
        require(recent_prefix_matches_discard_hint(recent_path, g.cached.size()), "matching prefix hint rejected");
        {
            std::fstream file(recent_path, std::ios::binary | std::ios::in | std::ios::out);
            llama_token changed = g.prefix.front() ^ 1;
            file.seekp(3 * sizeof(uint32_t)); file.write(reinterpret_cast<const char *>(&changed), sizeof changed); file.flush();
            require(!recent_prefix_matches_discard_hint(recent_path, g.cached.size()), "another profile must not be evicted by token counts alone");
            file.seekp(3 * sizeof(uint32_t)); file.write(reinterpret_cast<const char *>(g.prefix.data()), sizeof changed); file.flush();
        }
        g.recent_checked = false;
        g.recent_info = {};
        g.recent_tokens.clear(); // simulate the first inspection of a new model lifetime
        inspect_recent();
        require(!std::filesystem::exists(recent_path) && g.recent_tokens.empty() && g.recent_info.tokens == 0,
            "legacy short recent must be discarded without trusting its history metadata");
        require(save_checkpoint(recent_path, g.cached, {2, cache_identity(), g.cached.size()}, lab::max_recent_file_bytes) > 0,
            "could not reseed stale recent fixture for unload");
        Java_dev_koffient_lab_LlamaNative_unload(&env, nullptr);
        require(!std::filesystem::exists(recent_path), "short-tail unload retained/wrote a large recent snapshot");
        require(receipt.matches(receipt.path, receipt.identity, receipt.tokens), "skip changed the durable prefix");
        load();
        require(warm().value("restored", "") == "disk", "short-tail resume recomputed the fixed prefix");
        history.push_back(common_json{{"role", "assistant"}, {"content", first.value("content", "")}});
        history.push_back(common_json{{"role", "user"}, {"content", "What code did I give you? Reply with that code only."}});
        const auto resumed = run(history);
        require(resumed["metrics"]["prompt_cached"].get<size_t>() == prefix_tokens &&
                resumed["metrics"]["prompt_new"].get<size_t>() <= lab::prompt_batch,
            "resume must reuse prefix and rebuild only the short history tail");
        require(resumed.value("content", "").find("ORION") != std::string::npos, "short history was not reconstructed");
        const auto missing_prefix_tail = g.cached.size() - g.prefix.size();
        require(missing_prefix_tail > 0 && missing_prefix_tail <= lab::prompt_batch &&
                lab::skip_redundant_recent(g.prefix_receipt.status.st_size, g.prefix.size(), g.cached.size(),
                    g.prefix_receipt.matches(g.prefix_path, cache_identity(), g.prefix.size()), true, g.window.dropped_turns != 0),
            "missing-prefix fallback must exercise a state that would otherwise skip recent");
        // Missing prefix invalidates the receipt: do not promise cheap reconstruction in that case.
        const auto prefix_path = g.prefix_path;
        require(rename(prefix_path.c_str(), (prefix_path + ".held").c_str()) == 0, "cannot hide prefix fixture");
        Java_dev_koffient_lab_LlamaNative_unload(&env, nullptr);
        require(std::filesystem::exists(recent_path), "missing prefix must fall back to saving recent");
        require(rename((prefix_path + ".held").c_str(), prefix_path.c_str()) == 0, "cannot restore prefix fixture");
        load(); warm();
        run(history);
        const auto mutation_tail = g.cached.size() - g.prefix.size();
        require(mutation_tail > 0 && mutation_tail <= lab::prompt_batch &&
                g.prefix_receipt.matches(g.prefix_path, cache_identity(), g.prefix.size()),
            "mutation fallback requires a short tail and an initially valid receipt");
        // Remove only this disposable test cache so a surviving old file cannot satisfy the fallback assertion.
        if (std::filesystem::exists(recent_path)) require(remove(recent_path.c_str()) == 0, "cannot clear fixture recent");
        const auto mutation_receipt = g.prefix_receipt;
        {
            std::fstream file(g.prefix_path, std::ios::binary | std::ios::in | std::ios::out);
            file.seekg(64); char value = 0; file.read(&value, 1); value ^= 0x40;
            file.seekp(64); file.write(&value, 1); file.flush();
            require(file.good(), "cannot mutate prefix fixture");
        }
        const timespec mutation_times[2] = {{0, UTIME_OMIT}, {mutation_receipt.status.st_mtim.tv_sec + 1, 123456789}};
        require(utimensat(AT_FDCWD, g.prefix_path.c_str(), mutation_times, 0) == 0, "cannot advance mutation timestamp");
        require(!g.prefix_receipt.matches(g.prefix_path, cache_identity(), g.prefix.size()), "mutation did not invalidate receipt");
        lab::CheckpointInfo corrupted;
        require(!lab::inspect_checkpoint(g.prefix_path, lab::max_prefix_file_bytes, corrupted), "modified prefix passed integrity");
        const auto mutation_cached = g.cached.size();
        Java_dev_koffient_lab_LlamaNative_unload(&env, nullptr);
        require(lab::inspect_checkpoint(recent_path, lab::max_recent_file_bytes, corrupted) && corrupted.tokens == mutation_cached,
            "changed prefix must save a new recent rather than skip");
        load();
        require(warm().value("restored", "") == "none", "corrupted disk prefix was not rejected and recomputed");
        require(g.cached == g.prefix && lab::inspect_checkpoint(g.prefix_path, lab::max_prefix_file_bytes, corrupted),
            "recomputed prefix was not repaired and verified");
        require(run(history).value("content", "").find("ORION") != std::string::npos, "history was lost after corrupted prefix recovery");
        std::string long_prompt = "Remember the code ORION. ";
        for (int i = 0; i < 180; ++i) long_prompt += "amber ";
        long_prompt += "Reply exactly OK.";
        const auto long_answer = run(common_json::array({common_json{{"role", "system"}, {"content", system}},
            common_json{{"role", "user"}, {"content", long_prompt}}}));
        const auto long_tokens = g.cached;
        require(long_tokens.size() - prefix_tokens > lab::prompt_batch, "long-tail fixture is too short");
        const auto state_hash = native_state_fingerprint();
        Java_dev_koffient_lab_LlamaNative_unload(&env, nullptr);
        lab::CheckpointInfo recent;
        require(lab::inspect_checkpoint(recent_path, lab::max_recent_file_bytes, recent) && recent.tokens == long_tokens.size(),
            "long-tail recent was not saved intact");
        load(); warm(); inspect_recent();
        auto extended = long_tokens; extended.push_back(1);
        restore_recent_if_better(extended);
        require(g.cached == long_tokens && native_state_fingerprint() == state_hash, "long-tail restore lost exact KV state");
        // Plain-chat prefixes are cheap: retain their recent even when the tail fits one batch.
        const auto plain_tools = to_bytes(&env, "[]");
        prepare();
        const auto plain_warm = result(env, Java_dev_koffient_lab_LlamaNative_warmup(&env, nullptr, jsystem, plain_tools, false, jcache, &listener));
        const size_t plain_prefix_tokens = plain_warm["prefix_tokens"].get<size_t>();
        std::string plain_question = "Remember ORION. ";
        for (int i = 0; i < 80; ++i) plain_question += "amber ";
        plain_question += "Reply exactly OK.";
        const auto plain_input = to_bytes(&env, common_json::array({common_json{{"role", "system"}, {"content", system}},
            common_json{{"role", "user"}, {"content", plain_question}}}).dump());
        prepare();
        result(env, Java_dev_koffient_lab_LlamaNative_chat(&env, nullptr, plain_input, plain_tools, false, 16, &listener));
        const size_t plain_tail = g.cached.size() - plain_prefix_tokens;
        const size_t plain_cached = g.cached.size();
        require(plain_prefix_tokens == 43 && plain_tail > 0 && plain_tail <= lab::prompt_batch,
            "plain short-tail fixture does not match phone profile");
        Java_dev_koffient_lab_LlamaNative_unload(&env, nullptr);
        lab::CheckpointInfo plain_recent;
        require(lab::inspect_checkpoint(recent_path, lab::max_recent_file_bytes, plain_recent) && plain_recent.tokens == plain_cached,
            "useful small-prefix recent must still be saved");
        env.DeleteLocalRef(plain_tools); env.DeleteLocalRef(plain_input);
        std::cout << common_json{{"result", "PASS"}, {"mode", "recent-policy"}, {"model", argv[1]},
            {"prefix_tokens", prefix_tokens}, {"prefix_bytes", receipt.status.st_size}, {"short_tail_tokens", tail},
            {"short_recent_absent", true}, {"stale_recent_removed", true}, {"short_resume", resumed},
            {"memory_warmup_refreshed_receipt", true}, {"missing_prefix_tail_tokens", missing_prefix_tail},
            {"mutated_prefix_tail_tokens", mutation_tail}, {"mutated_prefix_fallback", true}, {"corrupted_prefix_recomputed", true},
            {"legacy_short_recent_discarded", true},
            {"missing_prefix_fallback", true}, {"long_tokens", long_tokens.size()}, {"long_recent_bytes", recent.state_bytes},
            {"plain_prefix_tokens", plain_prefix_tokens}, {"plain_tail_tokens", plain_tail},
            {"plain_recent_bytes", plain_recent.state_bytes + lab::checkpoint_trailer_bytes},
            {"long_kv_identical", true}}.dump(2) << '\n';
        return 0;
    }
    const auto first = chat("Return exactly OK.");
    require(first["metrics"]["prompt_cached"].get<size_t>() >= prefix_tokens, "first question failed to reuse warmup");
    // Exercise the real disk fallback even with a pure transformer, whose normal suffix rollback
    // succeeds. This is the same empty state left by a rejected rollback or failed decode.
    clear_cache();
    const auto second = chat("Say YES and nothing else.");
    require(second.value("content", "").find("<think>") == std::string::npos, "template thinking prefill leaked into visible content");
    require(second["metrics"]["prompt_cached"].get<size_t>() >= prefix_tokens, "new chat recomputed the fixed prefix");
    const auto checkpoint_path = g.prefix_path;
    const auto checkpoint_bytes = std::filesystem::file_size(checkpoint_path);

    Java_dev_koffient_lab_LlamaNative_unload(&env, nullptr);
    require(!g.model && !g.ctx && !g.pool && !g.smpl && g.cached.empty() && g.prefix.empty(), "unload retained native resources");
    load();
    const auto restored = warm();
    require(restored.value("restored", "") == "disk", "reload did not restore disk checkpoint");
    const auto repeated = chat("Say YES and nothing else.");
    require(repeated.value("content", "") == second.value("content", ""), "restored state changed deterministic output");

    // Simulate an interrupted/corrupt write. Recovery must clear stale memory, compute a fresh prefix
    // once, and atomically repair the checkpoint for the following request.
    {
        std::ofstream corrupt(checkpoint_path, std::ios::binary | std::ios::trunc);
        corrupt << "badcache";
    }
    clear_cache();
    const auto repaired = chat("Return exactly OK.");
    require(repaired["metrics"]["prompt_cached"].get<size_t>() == 0, "corrupt file was accepted");
    require(std::filesystem::file_size(checkpoint_path) > 8, "chat did not repair corrupted checkpoint");
    const auto after_repair = chat("Say YES and nothing else.");
    require(after_repair["metrics"]["prompt_cached"].get<size_t>() >= prefix_tokens, "repaired checkpoint was not reused");
    require(after_repair.value("content", "") == second.value("content", ""), "recomputed state changed deterministic output");

    // Same-size payload corruption must be caught before passing any damaged state to llama.cpp.
    {
        std::fstream corrupt(checkpoint_path, std::ios::binary | std::ios::in | std::ios::out);
        corrupt.seekg(64);
        char byte = 0;
        corrupt.read(&byte, 1);
        byte ^= 0x40;
        corrupt.seekp(64);
        corrupt.write(&byte, 1);
    }
    lab::CheckpointInfo damaged;
    require(!lab::inspect_checkpoint(checkpoint_path, lab::max_prefix_file_bytes, damaged), "same-size corruption was accepted");
    clear_cache();
    chat("Return exactly OK.");

    const auto empty_tools = to_bytes(&env, "[]");
    const auto warm_plain = [&] {
        prepare();
        return result(env, Java_dev_koffient_lab_LlamaNative_warmup(&env, nullptr, jsystem, empty_tools, false, jcache, &listener));
    };
    const auto run_plain = [&](const common_json & messages, int max_tokens) {
        const auto input = to_bytes(&env, messages.dump());
        prepare();
        auto output = result(env, Java_dev_koffient_lab_LlamaNative_chat(&env, nullptr, input, empty_tools, false, max_tokens, &listener));
        env.DeleteLocalRef(input);
        require(output.value("stop", "") != "error" && output.value("stop", "") != "timeout", "plain chat failed");
        return output;
    };
    const auto plain_prefix = warm_plain()["prefix_tokens"].get<size_t>();
    auto history = common_json::array({common_json{{"role", "system"}, {"content", system}},
        common_json{{"role", "user"}, {"content", "Write a detailed 600-word story about a traveler exploring an ancient city. Include conversations, descriptions, and several events."}}});
    cancel_at_delta = 48;
    deltas = graph_checks = 0;
    abort_armed = aborted_inside_graph = false;
    llama_set_abort_callback(g.ctx, controlled_abort, nullptr);
    const auto cancelled = run_plain(history, 256);
    require(aborted_inside_graph && cancelled.value("stop", "") == "cancel", "did not cancel inside the actual decode graph");
    require(g.cached.size() > plain_prefix + 24, "abort discarded valid conversation KV");
    require(native_state_fingerprint() == before_abort_state, "aborted graph mutated previously valid KV state");
    const auto retained_after_cancel = g.cached.size();
    cancel_at_delta = 0;
    abort_armed = false;
    llama_set_abort_callback(g.ctx, [](void *) { return should_abort(); }, nullptr);
    history.push_back(common_json{{"role", "assistant"}, {"content", cancelled.value("content", "")}});
    history.push_back(common_json{{"role", "user"}, {"content", "Continue the story in detail. Describe the next day of the journey in at least 500 words."}});
    const auto resumed = run_plain(history, 64);
    require(resumed["metrics"]["prompt_cached"].get<size_t>() > plain_prefix + 24, "continuation did not reuse the retained history");
    require(resumed["metrics"]["gen_tokens"].get<int>() >= 32, "long deterministic replay needs at least 32 output tokens");
    clear_cache();
    g.recent_tokens.clear();
    const auto cold_resumed = run_plain(history, 64);
    const bool cold_text_equal = resumed.value("content", "") == cold_resumed.value("content", "");

    // A real overflow must leave a stable window, not throw away another turn on every request.
    history = common_json::array({common_json{{"role", "system"}, {"content", system}}});
    for (int turn = 0; turn < 48; ++turn) {
        std::string passage = "Record " + std::to_string(turn) + ": ";
        for (int word = 0; word < 90; ++word) passage += "amber ";
        history.push_back(common_json{{"role", "user"}, {"content", passage}});
        history.push_back(common_json{{"role", "assistant"}, {"content", "Recorded."}});
    }
    history.push_back(common_json{{"role", "user"}, {"content", "Write a detailed 600-word story about a traveler exploring an ancient city. Include conversations and several events."}});
    const auto trimmed = run_plain(history, 64);
    require(trimmed["dropped_turns"].get<int>() > 0, "overflow fixture did not trim history");
    history.push_back(common_json{{"role", "assistant"}, {"content", trimmed.value("content", "")}});
    history.push_back(common_json{{"role", "user"}, {"content", "Continue the story in detail. Describe the next day of the journey in at least 500 words."}});
    const auto stable = run_plain(history, 64);
    require(stable["dropped_turns"] == trimmed["dropped_turns"], "trim boundary moved despite remaining context space");
    require(stable["metrics"]["prompt_cached"].get<size_t>() > plain_prefix + 500, "trimmed conversation was reprocessed on the next turn");
    require(stable["metrics"]["gen_tokens"].get<int>() >= 32, "snapshot replay needs a long output");
    const auto stable_window = g.window;
    const auto before_unload_state = native_state_fingerprint();
    Java_dev_koffient_lab_LlamaNative_unload(&env, nullptr);
    lab::CheckpointInfo recent;
    require(lab::inspect_checkpoint(std::string(argv[2]) + "/recent-v1.bin", lab::max_recent_file_bytes, recent), "recent checkpoint missing");
    require(recent.tokens > 1000 && recent.dropped_turns == stable_window.dropped_turns, "recent snapshot lost long history/window metadata");
    load();
    warm_plain();
    inspect_recent();
    auto extended = g.recent_tokens;
    extended.push_back(1); // only used to select the whole snapshot; never decoded
    restore_recent_if_better(extended);
    require(g.cached == g.recent_tokens && native_state_fingerprint() == before_unload_state,
        "recent snapshot did not restore exactly the same KV bytes");
    const auto after_background = run_plain(history, 64);
    require(after_background["dropped_turns"] == stable["dropped_turns"], "reload changed the trimmed conversation window");
    require(after_background["metrics"]["prompt_cached"].get<size_t>() > plain_prefix + 500, "reload reprocessed the long conversation");
    require(after_background["metrics"]["gen_tokens"].get<int>() >= 32, "snapshot continuation ended before 32 tokens");
    const bool restored_text_equal = after_background.value("content", "") == stable.value("content", "");

    Java_dev_koffient_lab_LlamaNative_unload(&env, nullptr);
    env.DeleteLocalRef(jmodel);
    env.DeleteLocalRef(jcache);
    env.DeleteLocalRef(jsystem);
    env.DeleteLocalRef(jtools);
    env.DeleteLocalRef(empty_tools);
    std::cout << common_json{{"model", argv[1]}, {"prefix_tokens", prefix_tokens},
        {"checkpoint_bytes", checkpoint_bytes}, {"new_chat_cached", second["metrics"]["prompt_cached"]},
        {"kv", kv_q8 ? "q8_0" : "f16"}, {"retained_after_cancel", retained_after_cancel},
        {"trim_dropped", stable["dropped_turns"]}, {"recent_tokens", recent.tokens}, {"recent_bytes", recent.state_bytes},
        {"kv_identical_after_abort", true}, {"kv_identical_after_restore", true},
        {"cold_text_equal", cold_text_equal}, {"restored_text_equal", restored_text_equal},
        {"restored", restored["restored"]}, {"result", "PASS"}}.dump() << '\n';
    return 0;
} catch (const std::exception & e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    free_all();
    return 1;
}
