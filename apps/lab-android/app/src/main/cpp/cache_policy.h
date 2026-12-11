#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace lab {

// Match the actual decode chunks. Reserving 512 while only decoding 128 keeps oversized graph
// buffers resident for the entire model lifetime, including when the UI is in the background.
constexpr int prompt_batch = 128;
constexpr size_t max_prefix_file_bytes = 192ULL * 1024 * 1024;
constexpr size_t max_recent_file_bytes = 256ULL * 1024 * 1024;
constexpr size_t max_cache_bytes = 512ULL * 1024 * 1024;

// The measured stock-tools case duplicated a 77 MB prefix to preserve just 20 tokens.
// Rebuild at most one prefill batch, and only for a large already durable prefix.
// Small plain-chat snapshots remain useful and keep the existing policy.
constexpr size_t redundant_prefix_min_bytes = 32ULL * 1024 * 1024;
inline bool skip_redundant_recent(size_t prefix_bytes, size_t prefix_tokens, size_t cached_tokens,
                                  bool usable_prefix, bool matching_prefix, bool trimmed_history) {
    return usable_prefix && matching_prefix && !trimmed_history && prefix_tokens > 0 &&
        prefix_bytes >= redundant_prefix_min_bytes && cached_tokens > prefix_tokens &&
        cached_tokens - prefix_tokens <= static_cast<size_t>(prompt_batch);
}

// Count from the durable ancestor, not the last unload. Several small continuations must
// eventually replace it once their cumulative prefill cost exceeds one batch.
inline bool retain_recent_ancestor(size_t recent_bytes, size_t recent_tokens, size_t cached_tokens,
                                    bool usable_recent, bool matching_ancestor, bool matching_window) {
    return usable_recent && matching_ancestor && matching_window && recent_tokens > 0 &&
        recent_bytes >= redundant_prefix_min_bytes && cached_tokens >= recent_tokens &&
        cached_tokens - recent_tokens <= static_cast<size_t>(prompt_batch);
}

inline uint64_t hash_bytes(const void * data, size_t n, uint64_t h = 14695981039346656037ULL) {
    const auto * p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

// File identity is intentionally part of the key: description and tensor size do not distinguish
// quantized/imatrix variants with different weights. This is a private cache, not a content hash.
inline uint64_t model_cache_identity(const std::string & path, uint64_t size, uint64_t inode,
                                    int64_t modified_sec, int64_t modified_ns,
                                    int64_t changed_sec, int64_t changed_ns) {
    const char version[] = "koffient-prefix-v3/llama-b12199/cpu-dotprod-fa0-batch128";
    uint64_t h = hash_bytes(version, sizeof version - 1);
    h = hash_bytes(path.data(), path.size(), h);
    const uint64_t fields[] = {size, inode, static_cast<uint64_t>(modified_sec),
        static_cast<uint64_t>(modified_ns), static_cast<uint64_t>(changed_sec), static_cast<uint64_t>(changed_ns)};
    return hash_bytes(fields, sizeof fields, h);
}

} // namespace lab
