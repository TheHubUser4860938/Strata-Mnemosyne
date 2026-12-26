// Host-only NCEPROF1 reader. The legacy writer stores native-endian integers
// in MoE ordinal, then expert ID order. Ranking and tie breaking belong to placement.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace strata::nemochonk {

inline bool read_expert_profile(const std::string& path, int layers, int experts,
                                std::vector<std::uint64_t>& out) {
    if (path.empty() || layers <= 0 || experts <= 0) return false;
    try {
        std::ifstream f(path, std::ios::binary);
        char magic[8];
        std::uint32_t dims[2];
        if (!f.read(magic, sizeof magic) || std::memcmp(magic, "NCEPROF1", sizeof magic) != 0 ||
            !f.read(reinterpret_cast<char*>(dims), sizeof dims) ||
            dims[0] != static_cast<unsigned>(layers) || dims[1] != static_cast<unsigned>(experts))
            return false;

        // Both caller dimensions now fit uint32_t. Check before narrowing or sizing in bytes.
        const auto count = std::uint64_t(layers) * std::uint64_t(experts);
        constexpr auto max_bytes = (std::numeric_limits<std::streamsize>::max)();
        if (count > out.max_size() || count > max_bytes / sizeof(std::uint64_t)) return false;

        // Bound growth even for a huge matching shape with a truncated payload.
        std::vector<std::uint64_t> counts;
        const auto total = static_cast<std::size_t>(count);
        while (counts.size() < total) {
            const auto offset = counts.size();
            const auto block = std::min<std::size_t>(16384, total - offset);
            counts.resize(offset + block);
            const auto bytes = static_cast<std::streamsize>(block * sizeof(std::uint64_t));
            if (!f.read(reinterpret_cast<char*>(counts.data() + offset), bytes)) return false;
        }
        out.swap(counts);  // Commit only the complete table; legacy ignores any trailing bytes.
        return true;
    } catch (const std::bad_alloc&) {
        return false;
    }
}

} // namespace strata::nemochonk
