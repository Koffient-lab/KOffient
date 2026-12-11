#pragma once

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace lab {

inline int cpu_count(uint64_t mask) {
    int count = 0;
    while (mask) { mask &= mask - 1; ++count; }
    return count;
}

// cpufreq/related_cpus is a whitespace-separated CPU list. Reject incomplete or malformed
// topology instead of guessing that a partial list describes a whole hardware cluster.
inline uint64_t related_cpu_mask(const std::string & text) {
    std::istringstream input(text);
    uint64_t mask = 0;
    int cpu;
    while (input >> cpu) {
        if (cpu < 0 || cpu >= 64) return 0;
        mask |= uint64_t{1} << cpu;
    }
    return input.eof() ? mask : 0;
}

struct ClusterCapacity { uint64_t mask; int active; };

inline int active_thread_budget(int requested, uint64_t mask, const std::vector<ClusterCapacity> & capacities) {
    if (!mask) return std::max(1, requested);
    int available = cpu_count(mask);
    uint64_t counted = 0;
    for (const auto & cluster : capacities) {
        const int width = cpu_count(cluster.mask);
        if (!width || (mask & cluster.mask) != cluster.mask || (counted & cluster.mask) ||
            cluster.active < 1 || cluster.active > width) continue;
        available -= width - cluster.active;
        counted |= cluster.mask;
    }
    return std::max(1, std::min(requested, available));
}

} // namespace lab
