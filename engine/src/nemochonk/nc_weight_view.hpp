// Host storage descriptors only. No allocation policy, kernel selection or dequantization.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace strata::nemochonk {

// A source keeps its mapping, immutable host buffer or open shard alive. Its base
// and extent must remain stable until the last view releases it.
struct WeightSource {
    virtual ~WeightSource() = default;
    virtual uint64_t size() const = 0;
    virtual const uint8_t* base() const = 0;  // null for a read-only file handle
    virtual bool read_at(uint64_t offset, void* dst, size_t bytes) const = 0;
};

struct WeightSpan {
    std::shared_ptr<const WeightSource> source;
    uint64_t offset = 0;
    uint64_t bytes = 0;

    bool absent() const { return !source && !offset && !bytes; }
    bool valid() const {
        return source && bytes && offset <= source->size() && bytes <= source->size() - offset;
    }
    WeightSpan slice(uint64_t start, uint64_t length) const {
        if (!valid() || !length || start > bytes || length > bytes - start) return {};
        return {source, offset + start, length};
    }
    const uint8_t* ptr() const {
        if (!valid() || !source->base() || offset + bytes > SIZE_MAX) return nullptr;
        return source->base() + offset;
    }
    uintptr_t alignment() const {
        const auto address = reinterpret_cast<uintptr_t>(ptr());
        return address & (uintptr_t{0} - address);  // zero: no direct address
    }
    bool read(void* dst, size_t n) const {
        if (!dst || !valid() || bytes != n) return false;
        if (const auto* p = ptr()) {
            std::memcpy(dst, p, n);
            return true;
        }
        return source->read_at(offset, dst, n);
    }
};

// Storage identities, not file-specific integer codes. In particular the two
// MXFP4 encodings occupy the same total bytes but have different nibble order.
enum class WeightCodec : uint8_t {
    Unknown, U8, U16, I16, I32, F16, BF16, F32, MXFP4_OCP, MXFP4_BLK,
    S2_E8P, S2_K, S3_K, S4_K, S5_K, S6_K, S8_K,
    IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS,
    Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
    IQ1_S
};

struct WeightBlock {
    uint16_t elements;
    uint16_t bytes;             // one complete block, except for separate planes
    uint16_t separate_scales;   // bytes in a second plane per block
    uint16_t scale_prefix;      // leading scale bytes, not a map of embedded codec fields
};

inline WeightBlock weight_block(WeightCodec codec) {
    switch (codec) {
        case WeightCodec::U8:        return {1, 1, 0, 0};
        case WeightCodec::U16:
        case WeightCodec::I16:
        case WeightCodec::F16:
        case WeightCodec::BF16:      return {1, 2, 0, 0};
        case WeightCodec::I32:
        case WeightCodec::F32:       return {1, 4, 0, 0};
        case WeightCodec::MXFP4_OCP: return {32, 16, 1, 0};
        case WeightCodec::MXFP4_BLK: return {32, 17, 0, 1};
        case WeightCodec::S2_K:
        case WeightCodec::S2_E8P:    return {256, 70, 0, 6};
        case WeightCodec::S3_K:      return {256, 102, 0, 6};
        case WeightCodec::S4_K:      return {256, 134, 0, 6};
        case WeightCodec::S5_K:      return {256, 166, 0, 6};
        case WeightCodec::S6_K:      return {256, 198, 0, 6};
        case WeightCodec::S8_K:      return {256, 262, 0, 6};
        case WeightCodec::IQ1_S:     return {256, 50, 0, 2};
        case WeightCodec::IQ1_M:     return {256, 56, 0, 0};
        case WeightCodec::IQ2_XXS:   return {256, 66, 0, 2};
        case WeightCodec::IQ2_XS:    return {256, 74, 0, 2};
        case WeightCodec::IQ2_S:     return {256, 82, 0, 2};
        case WeightCodec::IQ3_XXS:   return {256, 98, 0, 2};
        case WeightCodec::IQ3_S:     return {256, 110, 0, 2};
        case WeightCodec::IQ4_XS:    return {256, 136, 0, 8};
        case WeightCodec::Q4_0:      return {32, 18, 0, 2};
        case WeightCodec::Q4_1:      return {32, 20, 0, 4};
        case WeightCodec::Q5_0:      return {32, 22, 0, 2};
        case WeightCodec::Q5_1:      return {32, 24, 0, 4};
        case WeightCodec::Q8_0:      return {32, 34, 0, 2};
        case WeightCodec::Q2_K:      return {256, 84, 0, 16};
        case WeightCodec::Q3_K:      return {256, 110, 0, 0};
        case WeightCodec::Q4_K:      return {256, 144, 0, 16};
        case WeightCodec::Q5_K:      return {256, 176, 0, 16};
        case WeightCodec::Q6_K:      return {256, 210, 0, 0};
        default:                     return {};
    }
}

struct TensorView {
    WeightCodec codec = WeightCodec::Unknown;
    std::vector<int64_t> shape;  // logical, fastest axis last; no implicit row padding
    WeightSpan values;
    WeightSpan scales;
    WeightSpan tail;             // original stored bytes beyond this side's encoding
    bool fwht128 = false;        // trunk transform; expert transforms come from ExpertView

    uint64_t row_bytes() const { return stride(weight_block(codec).bytes); }
    uint64_t scale_row_bytes() const { return stride(weight_block(codec).separate_scales); }
    WeightSpan row(uint64_t i) const { return row_span(values, row_bytes(), i); }
    WeightSpan scale_row(uint64_t i) const { return row_span(scales, scale_row_bytes(), i); }

    bool valid() const {
        const uint64_t width = row_bytes();
        if (!width || !values.valid() || (fwht128 && shape.back() % 128)) return false;
        uint64_t rows = 1;
        for (size_t i = 0; i + 1 < shape.size(); ++i) {
            if (shape[i] <= 0 || uint64_t(shape[i]) > UINT64_MAX / rows) return false;
            rows *= uint64_t(shape[i]);
        }
        if (values.bytes % width || values.bytes / width != rows) return false;
        const uint64_t sw = scale_row_bytes();
        if (sw) {
            if (!scales.valid() || scales.bytes % sw || scales.bytes / sw != rows ||
                overlaps(values, scales)) return false;
        } else if (!scales.absent()) {
            return false;
        }
        const auto& last = sw ? scales : values;
        return tail.absent() || (tail.valid() && tail.source == last.source &&
                                tail.offset == last.offset + last.bytes && !overlaps(values, tail));
    }

private:
    static bool overlaps(const WeightSpan& a, const WeightSpan& b) {
        return a.source == b.source && a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes;
    }
    uint64_t stride(uint64_t bytes_per_block) const {
        if (!bytes_per_block || shape.empty() || shape.back() <= 0) return 0;
        const auto block = weight_block(codec).elements;
        const auto cols = uint64_t(shape.back());
        if (!block || cols % block || cols / block > UINT64_MAX / bytes_per_block) return 0;
        return cols / block * bytes_per_block;
    }
    WeightSpan row_span(const WeightSpan& plane, uint64_t width, uint64_t i) const {
        if (!width || !valid() || i >= plane.bytes / width) return {};
        return plane.slice(i * width, width);
    }
};

struct ExpertView {
    TensorView w1, w2;
    uint16_t raw_flags = 0;

    // NCX clears rotation per untouched planar MXFP4 side, not per expert.
    uint16_t effective_flags() const {
        uint16_t flags = raw_flags;
        if (w1.codec == WeightCodec::MXFP4_OCP) flags &= uint16_t(~1u);
        if (w2.codec == WeightCodec::MXFP4_OCP) flags &= uint16_t(~2u);
        return flags;
    }
};

}  // namespace strata::nemochonk
