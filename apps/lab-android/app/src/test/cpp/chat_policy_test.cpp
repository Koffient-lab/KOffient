#include "chat_policy.h"
#include "cache_policy.h"
#include "checkpoint_file.h"
#include "thread_policy.h"
#include "json_text.h"
#include "json.h"
#include "ggml.h"
#include <cstdlib>
#include <iostream>
#include <vector>
#include <fstream>
#include <fcntl.h>

// json.cpp's assertion hook; these policy tests do not link an inference backend.
void ggml_abort(const char *, int, const char *, ...) { std::abort(); }

void require(bool value, const char * label) {
    if (!value) { std::cerr << label << '\n'; std::exit(1); }
}

int main() {
    const std::string partial = "prefix " + std::string("\xF0\x9F", 2);
    bool invalid_utf8_rejected = false;
    try { common_json::parse("{\"content\":\"" + partial + "\"}"); }
    catch (...) { invalid_utf8_rejected = true; }
    require(invalid_utf8_rejected, "strict backend JSON parser rejects truncated UTF8");
    const auto partial_result = common_json::parse("{\"content\":\"" + lab::escape_json_text(partial) +
        "\",\"ok\":true,\"stop\":\"max\",\"metrics\":{\"gen_tokens\":7}}");
    require(partial_result.value("ok", false) && partial_result.value("content", "") == "prefix \xEF\xBF\xBD" &&
        partial_result["metrics"]["gen_tokens"].get<int>() == 7, "partial UTF8 replacement preserves answer and metrics");
    const std::string valid = "emoji \xF0\x9F\x98\x80 quote\" newline\n";
    require(common_json::parse("\"" + lab::escape_json_text(valid) + "\"").get<std::string>() == valid,
        "valid Unicode and escaped controls roundtrip unchanged");
    const std::string control("A\0B", 3);
    require(common_json::parse("\"" + lab::escape_json_text(control) + "\"").get<std::string>() == control,
        "embedded NUL is escaped without truncation");
    const uint64_t big = (1ULL << 4) | (1ULL << 5) | (1ULL << 6);
    require(lab::related_cpu_mask("4 5 6\n") == big, "cluster topology parsed");
    require(lab::related_cpu_mask("4 5 invalid") == 0 && lab::related_cpu_mask("64") == 0,
        "bad topology does not guess capacity");
    require(lab::active_thread_budget(3, big, {{big, 2}}) == 2,
        "core_ctl isolation caps graphs even when online mask still has three cores");
    require(lab::active_thread_budget(3, big, {{big, 3}}) == 3, "capacity recovery restores requested parallelism");
    require(lab::active_thread_budget(3, big, {{big, 0}}) == 3, "invalid sysfs value preserves configured limit");
    require(lab::active_thread_budget(3, big, {{big, 2}, {big, 2}}) == 2, "cluster cannot be counted twice");
    require(lab::active_thread_budget(2, big, {{big, 3}}) == 2, "capacity never raises user thread limit");
    require(lab::active_thread_budget(4, 0, {}) == 4 && lab::active_thread_budget(3, big, {}) == 3,
        "unavailable core_ctl keeps normal configuration");
    auto messages = common_json::parse(R"([
        {"role":"system","content":"keep system"},
        {"role":"user","content":"old"},
        {"role":"assistant","tool_calls":[{"id":"old-call"}]},
        {"role":"tool","tool_call_id":"old-call"},
        {"role":"assistant","content":"old answer"},
        {"role":"user","content":"latest"},
        {"role":"assistant","tool_calls":[{"id":"new-call"}]},
        {"role":"tool","tool_call_id":"new-call"}
    ])");
    require(lab::drop_oldest_turn(messages), "old turn is removable");
    require(messages.size() == 4, "entire old tool exchange removed");
    require(messages[0].value("content", "") == "keep system", "system survives");
    require(messages[1].value("content", "") == "latest", "latest user survives");
    require(messages[3].value("tool_call_id", "") == "new-call", "latest tool result retains its call");
    const auto unchanged = messages.dump();
    require(!lab::drop_oldest_turn(messages) && messages.dump() == unchanged, "latest turn is never truncated");
    auto no_user = common_json::parse(R"([{"role":"system","content":"long system"}])");
    require(!lab::drop_oldest_turn(no_user), "oversized system alone cannot be evicted");

    std::vector<int> cached{1, 2, 3, 4}, prompt{1, 2, 9};
    bool cleared = false;
    auto keep = lab::retain_prefix(cached, prompt,
        [](size_t n) { require(n == 2, "correct rollback position"); return false; },
        [&] { cleared = true; });
    require(keep == 0 && cached.empty() && cleared, "rejected rollback forces full recomputation");

    cached = {1, 2, 3, 4};
    cleared = false;
    keep = lab::retain_prefix(cached, prompt, [](size_t) { return true; }, [&] { cleared = true; });
    require(keep == 2 && cached == std::vector<int>({1, 2}) && !cleared, "accepted prefix is reusable");
    prompt = {1, 2};
    keep = lab::retain_prefix(cached, prompt, [](size_t) { return true; }, [] {});
    require(keep == 1, "identical prompt re-evaluates its last token for logits");
    prompt.clear();
    keep = lab::retain_prefix(cached, prompt, [](size_t) { return true; }, [] {});
    require(keep == 0 && cached.empty(), "empty prompt does not underflow prefix length");

    cached = {1, 2};
    prompt = {1, 2, 3};
    keep = lab::retain_prefix(cached, prompt,
        [](size_t) { require(false, "appending must not call native rollback"); return false; }, [] {});
    require(keep == 2, "complete cached sequence is reused for an append");

    // Model a recurrent backend: rewinding from a previous answer is unsupported, but its fixed
    // prefix snapshot is reusable. The actual new user tokens must still go through decode.
    cached = {1, 2, 3, 4};
    prompt = {1, 2, 9};
    const std::vector<int> checkpoint{1, 2};
    cleared = false;
    keep = lab::retain_prefix(cached, prompt, [](size_t) { return false; }, [&] { cleared = true; });
    require(keep == 0 && cleared, "recurrent rollback clears live sequence before restoring");
    int restores = 0;
    keep = lab::restore_matching_prefix(cached, prompt, checkpoint,
        [&] { ++restores; return true; }, [] {});
    require(keep == 2 && restores == 1 && cached == checkpoint, "recurrent fallback reuses fixed prefix");
    cached.clear();
    keep = lab::restore_matching_prefix(cached, prompt, checkpoint,
        [&] { ++restores; return true; }, [] {});
    require(keep == 2 && restores == 2, "empty state after decode failure can recover the same prefix");

    const auto never_restore = [] { require(false, "incompatible checkpoint must not load"); return true; };
    prompt = {1, 8, 9};
    require(lab::restore_matching_prefix(cached, prompt, checkpoint, never_restore, [] {}) == 0,
        "changed system or tools never reuse old snapshot");
    prompt = checkpoint;
    require(lab::restore_matching_prefix(cached, prompt, checkpoint, never_restore, [] {}) == 0,
        "exact snapshot is rejected because sequence states do not contain logits");
    prompt = {1};
    require(lab::restore_matching_prefix(cached, prompt, checkpoint, never_restore, [] {}) == 0,
        "longer snapshot cannot overrun a shorter prompt");
    prompt = {1, 2, 9};
    cleared = false;
    keep = lab::restore_matching_prefix(cached, prompt, checkpoint, [] { return false; }, [&] { cleared = true; });
    require(keep == 0 && cleared && cached.empty(), "corrupt or missing snapshot leaves no stale token state");

    const auto identity = lab::model_cache_identity("/models/a.gguf", 100, 1, 2, 3, 4, 5);
    require(identity == lab::model_cache_identity("/models/a.gguf", 100, 1, 2, 3, 4, 5), "identity stable for unchanged file");
    require(identity != lab::model_cache_identity("/models/b.gguf", 100, 1, 2, 3, 4, 5),
        "equal size and model description do not alias different file paths");
    require(identity != lab::model_cache_identity("/models/a.gguf", 100, 2, 2, 3, 4, 5),
        "replaced model at the same path invalidates the cache");
    require(identity != lab::model_cache_identity("/models/a.gguf", 100, 1, 2, 4, 4, 5),
        "in-place model modification invalidates the cache");
    require(identity != lab::model_cache_identity("/models/a.gguf", 100, 1, 2, 3, 4, 6),
        "file change time prevents reuse when modification time is preserved");

    auto window_messages = common_json::parse(R"([{"role":"system","content":"s"},
        {"role":"user","content":"old"},{"role":"assistant","content":"a"},
        {"role":"user","content":"kept"}])");
    auto hashes = lab::history_fingerprints(window_messages);
    const lab::HistoryWindow window{1, hashes.size(), hashes.back()};
    window_messages.push_back(common_json{{"role", "assistant"}, {"content", "new answer"}});
    window_messages.push_back(common_json{{"role", "user"}, {"content", "next question"}});
    require(lab::matches_window(window, lab::history_fingerprints(window_messages)), "appending turns preserves the trim window");
    window_messages[1]["content"] = "different chat";
    require(!lab::matches_window(window, lab::history_fingerprints(window_messages)), "another conversation cannot inherit the window");
    require(lab::prompt_window_limit(4096, 512, false) == 3583 && lab::prompt_window_limit(4096, 512, true) == 2048,
        "overflow leaves headroom but normal turns may use it");

    const std::string fixture = "checkpoint-policy-test.bin";
    const size_t large = lab::redundant_prefix_min_bytes;
    require(lab::skip_redundant_recent(77354564, 1233, 1253, true, true, false), "stock tools plus short tail avoids duplicate snapshot");
    require(!lab::skip_redundant_recent(3000000, 43, 143, true, true, false), "small plain-chat prefix retains useful recent snapshot");
    require(lab::skip_redundant_recent(large, 1000, 1128, true, true, false), "one prefill batch is the inclusive rebuild bound");
    require(!lab::skip_redundant_recent(large, 1000, 1129, true, true, false), "longer tails retain snapshot");
    require(!lab::skip_redundant_recent(large - 1, 1000, 1020, true, true, false), "prefix byte threshold is bounded");
    require(!lab::skip_redundant_recent(large, 1000, 1020, false, true, false), "missing or changed disk prefix retains recent");
    require(!lab::skip_redundant_recent(large, 1000, 1020, true, false, false), "different live prefix retains recent");
    require(!lab::skip_redundant_recent(large, 1000, 1020, true, true, true), "trimmed history keeps its saved window");
    require(!lab::skip_redundant_recent(large, 1000, 999, true, true, false), "short cached state cannot underflow tail size");
    require(!lab::skip_redundant_recent(large, 0, 20, true, true, false), "empty prefix is not reusable");
    require(lab::retain_recent_ancestor(93164036, 1485, 1509, true, true, true), "large recent retains a verified short continuation");
    require(lab::retain_recent_ancestor(large, 1485, 1613, true, true, true), "ancestor tail bound includes 128 cumulative tokens");
    require(!lab::retain_recent_ancestor(large, 1485, 1614, true, true, true), "129 cumulative tokens require a new checkpoint");
    require(!lab::retain_recent_ancestor(large - 1, 1485, 1509, true, true, true), "small recent keeps previous save policy");
    require(!lab::retain_recent_ancestor(large, 1485, 1509, false, true, true), "missing changed or unverified ancestor cannot skip save");
    require(!lab::retain_recent_ancestor(large, 1485, 1509, true, false, true), "another token branch cannot retain ancestor");
    require(!lab::retain_recent_ancestor(large, 1485, 1509, true, true, false), "changed trim window cannot retain ancestor");
    require(!lab::retain_recent_ancestor(large, 1485, 1484, true, true, true), "ancestor difference cannot underflow");
    require(lab::retain_recent_ancestor(large, 1485, 1485, true, true, true), "exact unchanged ancestor needs no rewrite even when dirty");
    require(!lab::retain_recent_ancestor(large, 0, 20, true, true, true), "empty recent cannot be an ancestor");
    const lab::CheckpointInfo original_window{2, 123, 80, 2, 5, 987};
    require(lab::same_checkpoint_window(original_window, original_window), "same trimmed window is reusable");
    for (int field = 0; field < 3; ++field) {
        auto other = original_window;
        if (field == 0) ++other.dropped_turns;
        if (field == 1) ++other.prefix_messages;
        if (field == 2) ++other.prefix_hash;
        require(!lab::same_checkpoint_window(original_window, other), "every trim-window field must match exactly");
    }
    {
        std::ofstream file(fixture, std::ios::binary);
        file << std::string(4096, 'x');
    }
    lab::CheckpointInfo seal{2, 123, 80, 2, 5, 987};
    require(lab::seal_checkpoint(fixture, seal, 8192) == 4096 + lab::checkpoint_trailer_bytes, "bounded checkpoint sealed");
    lab::CheckpointInfo read;
    require(lab::inspect_checkpoint(fixture, 8192, read) && read.identity == 123 && read.prefix_hash == 987,
        "verified trailer retains identity/window metadata");
    lab::CheckpointReceipt receipt;
    receipt.remember(fixture, read.identity, read.tokens, read.state_bytes + lab::checkpoint_trailer_bytes);
    require(receipt.matches(fixture, 123, 80), "unchanged verified checkpoint receipt is usable");
    require(!receipt.matches(fixture, 124, 80) && !receipt.matches(fixture, 123, 81), "receipt binds identity and token count");
    require(!receipt.matches(fixture + ".other", 123, 80), "receipt binds the path");
    require(!lab::inspect_checkpoint(fixture, 4096, read), "oversized checkpoint rejected before reading payload");
    {
        std::fstream file(fixture, std::ios::in | std::ios::out | std::ios::binary);
        file.seekp(2000);
        file.put('y');
    }
    const timespec mutation_times[2] = {{0, UTIME_OMIT}, {receipt.status.st_mtim.tv_sec + 1, 123456789}};
    require(utimensat(AT_FDCWD, fixture.c_str(), mutation_times, 0) == 0,
        "force a deterministic timestamp change independent of filesystem clock ticks");
    require(!lab::inspect_checkpoint(fixture, 8192, read), "same-length payload corruption rejected");
    lab::CheckpointInfo hint;
    require(lab::read_checkpoint_discard_hint(fixture, 8192, hint) && hint.tokens == 80,
        "discard hint is deliberately untrusted and cannot substitute for integrity validation");
    require(!receipt.matches(fixture, 123, 80), "same-length mutation invalidates write-skip receipt");
    receipt.remember(fixture, 123, 80, 999);
    require(!receipt.matches(fixture, 123, 80), "unexpected saved size cannot establish a receipt");
    std::remove(fixture.c_str());
    require(!receipt.matches(fixture, 123, 80), "removed checkpoint has no usable receipt");
    std::cout << "Chat policy regressions passed\n";
}
