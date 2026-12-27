// Local, target-only text prefill. No pending prediction, sampling, draft,
// vision, scratch, counters, addresses or checkpoint references.
#pragma once

#include "nc_nano_forward.hpp"
#include "third_party/zstd-dec/common/xxhash.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <optional>
#include <span>
#include <vector>

namespace strata::nemochonk::nano::image {

struct Pin {
    uint64_t model, contract;
    uint32_t kv_row_bytes, context;
    bool operator==(const Pin&) const = default;
};

// Payload in state-index order, not block order: 32 x (BF16 history, FP32
// SSM), 8 x (K, V, BF16 index), then one FP32 logit row. No page padding.
constexpr uint32_t gdp_count = 32, dsa_count = 8;
constexpr size_t history_bytes = (taps - 1) * conv_rows * sizeof(uint16_t);
constexpr size_t ssm_bytes = heads * qk_dim * v_dim * sizeof(float);
constexpr size_t logits_bytes = vocabulary * sizeof(float);
struct Layout {
    size_t kv_bytes, index_bytes; // per plane, only the committed rows
    size_t payload_bytes, encoded_bytes;
    uint32_t frames;
};

namespace detail {
// Native byte order: fixed header, int32 IDs, uint8 widths, payload, XXH64.
struct Header {
    char magic[4];
    uint32_t version;
    Pin pin;
    uint32_t rows, frames, gdp, dsa, index_width, logits;
    uint64_t payload;
    bool operator==(const Header&) const = default;
};
static_assert(sizeof(Header) == 64 && sizeof(int) == 4 && sizeof(float) == 4);

inline Header header(Pin pin, size_t rows, const Layout& l) {
    return {{'N','C','N','I'}, 1, pin, uint32_t(rows), l.frames,
            gdp_count, dsa_count, index_dim, vocabulary, l.payload_bytes};
}

inline bool valid_prefix(std::span<const int> ids, std::span<const uint8_t> widths) {
    int left = int(ids.size());
    for (int width : widths) {
        if (width < 9 || width != (left > 31 ? std::min(31, left - 9) : left)) return false;
        left -= width;
    }
    return !left && std::all_of(ids.begin(), ids.end(), [](int id) { return id >= 0 && id < vocabulary; });
}
} // namespace detail

// Preflight for Snapshot::prepare or SnapshotStore::can_save. Each plane is
// at most 512 MiB, but the full image can exceed 10 GiB.
[[nodiscard]] inline std::optional<Layout> layout(Pin pin, size_t rows) {
    if ((pin.kv_row_bytes != 272 && pin.kv_row_bytes != 512) ||
        pin.context > max_greedy_context || rows < 9 || rows > pin.context) return std::nullopt;
    const size_t kv = rows * pin.kv_row_bytes, index = rows * index_dim * sizeof(uint16_t);
    const uint32_t frames = uint32_t((rows + 30) / 31);
    const uint64_t payload = gdp_count * (history_bytes + ssm_bytes) +
                             uint64_t(dsa_count) * (2 * kv + index) + logits_bytes;
    const uint64_t total = sizeof(detail::Header) + rows * sizeof(int) + frames + payload + sizeof(uint64_t);
    if (total > SIZE_MAX) return std::nullopt;
    return Layout{kv, index, size_t(payload), size_t(total), frames};
}

// out is exclusive staging, disjoint from the inputs. Budget is for encoded
// bytes; the RAM owner separately charges metadata and retained capacity.
// write(span) must finish all transfers and return the exact byte count.
// Failure leaves out empty; exceptions from the writer propagate.
template<class Write>
[[nodiscard]] bool encode(Pin pin, std::span<const int> ids, std::span<const uint8_t> widths,
                          size_t budget, std::vector<uint8_t>& out, Write&& write) {
    out.clear();
    const auto l = layout(pin, ids.size());
    if (!l || l->encoded_bytes > budget || l->encoded_bytes > out.max_size() ||
        widths.size() != l->frames || !detail::valid_prefix(ids, widths)) return false;
    try { out.resize(l->encoded_bytes); }
    catch (const std::bad_alloc&) { return false; }

    const auto h = detail::header(pin, ids.size(), *l);
    std::memcpy(out.data(), &h, sizeof(h));
    std::memcpy(out.data() + sizeof(h), ids.data(), ids.size_bytes());
    const size_t off = sizeof(h) + ids.size_bytes();
    std::memcpy(out.data() + off, widths.data(), widths.size());
    const auto payload = std::span(out).subspan(off + widths.size(), l->payload_bytes);
    try {
        if (write(payload) != payload.size()) { out.clear(); return false; }
    } catch (...) {
        out.clear();
        throw;
    }
    const size_t n = out.size() - sizeof(uint64_t);
    const uint64_t sum = XXH64(out.data(), n, 0);
    std::memcpy(out.data() + n, &sum, sizeof(sum));
    return true;
}

struct View {
    std::vector<int> ids;
    std::vector<uint8_t> widths;
    std::span<const uint8_t> payload; // borrows immutable, possibly unaligned bytes
};

// Corruption detection, not authentication. The owner must verify the entire
// payload (including finiteness) and any RAM lookup IDs before H2D or restore.
[[nodiscard]] inline std::optional<View> decode(Pin pin, std::span<const uint8_t> bytes, size_t budget) try {
    detail::Header h;
    if (bytes.size() < sizeof(h) || bytes.size() > budget) return std::nullopt;
    std::memcpy(&h, bytes.data(), sizeof(h));
    const auto l = layout(pin, h.rows);
    if (!l || bytes.size() != l->encoded_bytes || h != detail::header(pin, h.rows, *l)) return std::nullopt;
    uint64_t sum;
    const size_t n = bytes.size() - sizeof(sum);
    std::memcpy(&sum, bytes.data() + n, sizeof(sum));
    if (XXH64(bytes.data(), n, 0) != sum) return std::nullopt;

    View v;
    v.ids.resize(h.rows);
    const size_t id_bytes = h.rows * sizeof(int);
    std::memcpy(v.ids.data(), bytes.data() + sizeof(h), id_bytes);
    const auto widths = bytes.subspan(sizeof(h) + id_bytes, h.frames);
    if (!detail::valid_prefix(v.ids, widths)) return std::nullopt;
    v.widths.assign(widths.begin(), widths.end());
    v.payload = bytes.subspan(sizeof(h) + id_bytes + h.frames, l->payload_bytes);
    return v;
} catch (const std::bad_alloc&) {
    return std::nullopt;
}

} // namespace strata::nemochonk::nano::image
