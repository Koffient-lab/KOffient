#pragma once

#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <vector>
#include "cache_policy.h"

namespace lab {

struct HistoryWindow {
    size_t dropped_turns = 0;
    size_t prefix_messages = 0;
    uint64_t prefix_hash = 0;
};

// Small fingerprints let the native window follow an unchanged conversation without retaining
// another copy of its text. Includes the retained user message, so unrelated chats cannot inherit it.
template <typename Json>
std::vector<uint64_t> history_fingerprints(const Json & messages) {
    std::vector<uint64_t> hashes;
    uint64_t hash = 14695981039346656037ULL;
    for (const auto & message : messages) {
        const auto text = message.dump();
        const uint64_t length = text.size();
        hash = hash_bytes(&length, sizeof length, hash);
        hash = hash_bytes(text.data(), text.size(), hash);
        hashes.push_back(hash);
    }
    return hashes;
}

inline bool matches_window(const HistoryWindow & window, const std::vector<uint64_t> & hashes) {
    return window.dropped_turns > 0 && window.prefix_messages > 0 &&
        window.prefix_messages <= hashes.size() && hashes[window.prefix_messages - 1] == window.prefix_hash;
}

// Start trimming only at the hard limit, then leave room for several subsequent turns.
inline size_t prompt_window_limit(size_t context, size_t reserve, bool trimming) {
    const size_t hard = context > reserve + 1 ? context - reserve - 1 : 0;
    return trimming ? std::min(hard, context / 2) : hard;
}

// Keep system messages and the latest user turn with its complete chain of assistant/tool messages.
template <typename Json>
bool drop_oldest_turn(Json & messages) {
    size_t first = messages.size(), next = messages.size();
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].value("role", "") != "user") continue;
        if (first == messages.size()) first = i;
        else { next = i; break; }
    }
    if (next == messages.size()) return false;
    for (size_t i = first; i < next; ++i) messages.erase(first);
    return true;
}

// The token vector is only valid if the native memory accepted the same rollback.
template <typename Tokens, typename Remove, typename Clear>
size_t retain_prefix(Tokens & cached, const Tokens & prompt, Remove remove, Clear clear) {
    size_t keep = 0;
    while (keep < cached.size() && keep < prompt.size() && cached[keep] == prompt[keep]) ++keep;
    if (keep > 0 && keep == prompt.size()) --keep; // re-evaluate the last token to obtain logits
    // Appending to the complete cached sequence needs no rollback. In particular, do not ask a
    // recurrent backend to rewind when it already holds exactly the required state.
    if (keep < cached.size() && !remove(keep)) {
        clear();
        keep = 0;
    }
    cached.resize(keep);
    return keep;
}

// A sequence snapshot has no logits. It must leave at least one new prompt token to evaluate.
template <typename Tokens>
bool usable_checkpoint(const Tokens & checkpoint, const Tokens & prompt) {
    return !checkpoint.empty() && checkpoint.size() < prompt.size() &&
        std::equal(checkpoint.begin(), checkpoint.end(), prompt.begin());
}

// Hybrid/recurrent models cannot rewind an arbitrary suffix. Reuse the saved system/tools state
// instead of paying for the same fixed prefix again after every new chat or failed decode.
template <typename Tokens, typename Restore, typename Clear>
size_t restore_matching_prefix(Tokens & cached, const Tokens & prompt, const Tokens & checkpoint,
                               Restore restore, Clear clear) {
    if (!usable_checkpoint(checkpoint, prompt)) return 0;
    if (!restore()) {
        clear();
        cached.clear();
        return 0;
    }
    cached = checkpoint;
    return cached.size();
}

} // namespace lab
