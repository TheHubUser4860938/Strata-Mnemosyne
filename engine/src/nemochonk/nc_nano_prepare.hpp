// Host staging for Nano trunk operations, independent of the source reader.
#pragma once

#include "nc_host_qscale.hpp"
#include "nc_nano_block.hpp"
#include <type_traits>

namespace strata::nemochonk::nano {

inline bool finite_bf16(uint16_t x) {
    return (x & 0x7f80u) != 0x7f80u;
}

// Small vectors enter the math as either BF16 or F32, regardless of storage.
template<class T>
std::optional<std::vector<T>> prepare_vector(const TensorView& t, size_t n) {
    static_assert(std::is_same_v<T, uint16_t> || std::is_same_v<T, float>);
    if (!n || n > hidden || t.shape != std::vector<int64_t>{int64_t(n)} ||
        !t.valid() || t.fwht128 || !t.tail.absent()) return std::nullopt;
    std::vector<T> out(n);
    if (t.codec == WeightCodec::BF16) {
        std::vector<uint16_t> src(n);
        if (!t.values.read(src.data(), n * sizeof(uint16_t))) return std::nullopt;
        for (size_t i = 0; i < n; ++i) {
            if (!finite_bf16(src[i])) return std::nullopt;
            if constexpr (std::is_same_v<T, float>) out[i] = host_bf16_to_f32(src[i]);
            else out[i] = src[i];
        }
    } else if (t.codec == WeightCodec::F32) {
        std::vector<float> src(n);
        if (!t.values.read(src.data(), n * sizeof(float))) return std::nullopt;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(src[i])) return std::nullopt;
            if constexpr (std::is_same_v<T, float>) out[i] = src[i];
            else {
                out[i] = host_f32_to_bf16(src[i]);
                if (!finite_bf16(out[i])) return std::nullopt;
            }
        }
    } else return std::nullopt;
    return out;
}

struct MatrixRows {
    WeightCodec codec;
    bool fwht128;
    std::vector<uint16_t> bits;
    std::vector<uint8_t> packed;
};

// Stack projections only when every row has the same device representation.
// Concatenate into private staging, never write back to the mapped source.
inline std::optional<MatrixRows> prepare_matrix(const Linear* parts, size_t count, int n, int k) {
    if (!parts || !count || count > projection_rows.size() ||
        n <= 0 || n > input_rows || k <= 0 || k > dense) return std::nullopt;
    const auto codec = parts[0].weight.codec;
    const bool rotate = parts[0].weight.fwht128;
    if (codec == WeightCodec::S8_K && k % 512) return std::nullopt;
    int left = n;
    for (size_t i = 0; i < count; ++i) {
        const auto& w = parts[i].weight;
        if (w.shape.size() != 2 || w.shape[0] <= 0 || w.shape[0] > left ||
            w.codec != codec || w.fwht128 != rotate || !binding::matrix(w, int(w.shape[0]), k))
            return std::nullopt;
        if (const auto& s = parts[i].qscale) {
            if (codec != WeightCodec::BF16 || k % 32 || s->codec != WeightCodec::F32 ||
                s->shape != std::vector<int64_t>{w.shape[0], k/32} || s->fwht128 ||
                !s->tail.absent() || !s->valid()) return std::nullopt;
        }
        left -= int(w.shape[0]);
    }
    if (left) return std::nullopt;

    MatrixRows result{codec, rotate, {}, {}};
    const size_t stride = parts[0].weight.row_bytes();
    if (codec == WeightCodec::BF16) result.bits.resize(size_t(n) * k);
    else result.packed.resize(size_t(n) * stride);
    size_t offset = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& w = parts[i].weight;
        const size_t rows = size_t(w.shape[0]);
        if (codec == WeightCodec::BF16) {
            auto* dst = result.bits.data() + offset * k;
            if (!w.values.read(dst, rows * stride) || !std::all_of(dst, dst + rows * k, finite_bf16))
                return std::nullopt;
            if (const auto& s = parts[i].qscale) {
                std::vector<float> scales(rows * (k/32));
                if (!s->values.read(scales.data(), scales.size() * sizeof(float))) return std::nullopt;
                for (float v : scales) {
                    if (!std::isfinite(v) || (v > 0 && !std::isfinite(1.0f/v))) return std::nullopt;
                }
                host_apply_qscale(int(rows), k, dst, scales);
                if (!std::all_of(dst, dst + rows * k, finite_bf16)) return std::nullopt;
            }
        } else if (!w.values.read(result.packed.data() + offset * stride, rows * stride)) {
            return std::nullopt;
        }
        offset += rows;
    }
    return result;
}

}  // namespace strata::nemochonk::nano
