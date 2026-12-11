#pragma once

#include "cache_policy.h"
#include <array>
#include <algorithm>
#include <cstdio>
#include <sys/stat.h>
#include <unistd.h>

namespace lab {

// Private, versioned cache trailer. Both Android ARM64 and the supported host probes are little
// endian. The llama sequence payload remains streamed in its native format at offset zero.
struct CheckpointInfo {
    uint64_t kind = 0; // 1 = fixed prefix, 2 = most recent conversation
    uint64_t identity = 0;
    uint64_t tokens = 0;
    uint64_t dropped_turns = 0;
    uint64_t prefix_messages = 0;
    uint64_t prefix_hash = 0;
    uint64_t state_bytes = 0;
};
inline bool same_checkpoint_window(const CheckpointInfo & a, const CheckpointInfo & b) {
    return a.dropped_turns == b.dropped_turns && a.prefix_messages == b.prefix_messages &&
        a.prefix_hash == b.prefix_hash;
}
constexpr size_t checkpoint_trailer_bytes = 10 * sizeof(uint64_t);
constexpr uint64_t checkpoint_magic = 0x4b4f464643414348ULL;

// Receipt of a successful save/verified restore. Used only to decide whether an optional
// recent write is worth doing, never to bypass integrity checks when loading a checkpoint.
struct CheckpointReceipt {
    std::string path;
    uint64_t identity = 0, tokens = 0;
    struct stat status {};

    void remember(const std::string & file, uint64_t key, uint64_t count, uint64_t bytes) {
        *this = {};
        struct stat current {};
        if (stat(file.c_str(), &current) != 0 || !S_ISREG(current.st_mode) ||
            current.st_size <= static_cast<long>(checkpoint_trailer_bytes) ||
            static_cast<uint64_t>(current.st_size) != bytes) return;
        path = file; identity = key; tokens = count; status = current;
    }
    bool matches(const std::string & file, uint64_t key, uint64_t count) const {
        if (path.empty() || path != file || identity != key || tokens != count) return false;
        struct stat current {};
        return stat(file.c_str(), &current) == 0 && S_ISREG(current.st_mode) &&
            current.st_dev == status.st_dev && current.st_ino == status.st_ino && current.st_size == status.st_size &&
            current.st_mtim.tv_sec == status.st_mtim.tv_sec && current.st_mtim.tv_nsec == status.st_mtim.tv_nsec &&
            current.st_ctim.tv_sec == status.st_ctim.tv_sec && current.st_ctim.tv_nsec == status.st_ctim.tv_nsec;
    }
};

inline bool hash_file(FILE * file, uint64_t bytes, uint64_t & hash) {
    std::array<unsigned char, 65536> buffer;
    if (fseek(file, 0, SEEK_SET) != 0) return false;
    hash = 14695981039346656037ULL;
    while (bytes > 0) {
        const size_t size = std::min<uint64_t>(buffer.size(), bytes);
        if (fread(buffer.data(), 1, size, file) != size) return false;
        hash = hash_bytes(buffer.data(), size, hash);
        bytes -= size;
    }
    return true;
}

inline size_t seal_checkpoint(const std::string & path, CheckpointInfo info, size_t budget) {
    struct stat status {};
    if (budget <= checkpoint_trailer_bytes || stat(path.c_str(), &status) != 0 || status.st_size <= 0 ||
        static_cast<uint64_t>(status.st_size) > budget - checkpoint_trailer_bytes) return 0;
    FILE * file = fopen(path.c_str(), "r+b");
    if (!file) return 0;
    info.state_bytes = status.st_size;
    std::array<uint64_t, 10> trailer = {checkpoint_magic, 1, info.kind, info.identity, info.tokens,
        info.dropped_turns, info.prefix_messages, info.prefix_hash, info.state_bytes, 0};
    uint64_t hash = 0;
    bool ok = hash_file(file, info.state_bytes, hash);
    trailer.back() = hash_bytes(trailer.data(), checkpoint_trailer_bytes - sizeof(uint64_t), hash);
    if (ok) ok = fwrite(trailer.data(), 1, checkpoint_trailer_bytes, file) == checkpoint_trailer_bytes;
    if (ok) ok = fflush(file) == 0 && fsync(fileno(file)) == 0;
    if (fclose(file) != 0) ok = false;
    return ok ? info.state_bytes + checkpoint_trailer_bytes : 0;
}

inline bool inspect_checkpoint(const std::string & path, size_t budget, CheckpointInfo & info) {
    struct stat status {};
    if (stat(path.c_str(), &status) != 0 || !S_ISREG(status.st_mode) ||
        status.st_size <= static_cast<long>(checkpoint_trailer_bytes) ||
        static_cast<uint64_t>(status.st_size) > budget) return false;
    FILE * file = fopen(path.c_str(), "rb");
    if (!file) return false;
    std::array<uint64_t, 10> trailer {};
    bool ok = fseek(file, -static_cast<long>(checkpoint_trailer_bytes), SEEK_END) == 0 &&
        fread(trailer.data(), 1, checkpoint_trailer_bytes, file) == checkpoint_trailer_bytes &&
        trailer[0] == checkpoint_magic && trailer[1] == 1 &&
        trailer[8] == static_cast<uint64_t>(status.st_size) - checkpoint_trailer_bytes;
    uint64_t hash = 0;
    if (ok) ok = hash_file(file, trailer[8], hash) &&
        hash_bytes(trailer.data(), checkpoint_trailer_bytes - sizeof(uint64_t), hash) == trailer[9];
    fclose(file);
    if (!ok) return false;
    info = {trailer[2], trailer[3], trailer[4], trailer[5], trailer[6], trailer[7], trailer[8]};
    return true;
}

// Untrusted hints may only cause eviction of a disposable file. Never use these fields for
// history trimming, token reuse or loading state: those still require inspect_checkpoint().
inline bool read_checkpoint_discard_hint(const std::string & path, size_t budget, CheckpointInfo & info) {
    struct stat status {};
    if (stat(path.c_str(), &status) != 0 || !S_ISREG(status.st_mode) ||
        status.st_size <= static_cast<long>(checkpoint_trailer_bytes) ||
        static_cast<uint64_t>(status.st_size) > budget) return false;
    FILE * file = fopen(path.c_str(), "rb");
    if (!file) return false;
    std::array<uint64_t, 10> trailer {};
    const bool ok = fseek(file, -static_cast<long>(checkpoint_trailer_bytes), SEEK_END) == 0 &&
        fread(trailer.data(), 1, checkpoint_trailer_bytes, file) == checkpoint_trailer_bytes &&
        trailer[0] == checkpoint_magic && trailer[1] == 1 &&
        trailer[8] == static_cast<uint64_t>(status.st_size) - checkpoint_trailer_bytes;
    fclose(file);
    if (ok) info = {trailer[2], trailer[3], trailer[4], trailer[5], trailer[6], trailer[7], trailer[8]};
    return ok;
}

} // namespace lab
