#pragma once

#include "nc_nano_placement.hpp"
#include "nc_nano_slab.hpp"
#include <cstdint>
#include <new>
#include <optional>
#include <utility>
#include <vector>

namespace strata::nemochonk::nano {

// Immutable CPU complement of one fixed Split placement. The ceiling and
// bytes() count only the owned W1/S1/W2/S2 payload, not host metadata.
class ColdBacking {
    static constexpr uint32_t side_bytes = uint32_t(latent) * intermediate / 32 * 17;
    static constexpr uint32_t slab_bytes = 2 * side_bytes;
    std::vector<int> index_; // global expert -> cold slab, -1 for a resident
    std::vector<ExpertSlab> slabs_;

    ColdBacking() = default;

public:
    ColdBacking(ColdBacking&&) noexcept = default;
    ColdBacking& operator=(ColdBacking&&) noexcept = default;

    static std::optional<ColdBacking> make(const ModelPlan& model, const Placement& p,
                                           uint64_t ceiling) try {
        const int resident = p.layers.front().resident;
        if (model.moe_ids.size() != p.layers.size() || model.experts_per_layer != experts ||
            model.experts.size() != p.layers.size() * experts || resident < 0 || resident > experts ||
            p.pool.size() != p.layers.size() * resident || p.bytes != uint64_t(p.pool.size()) * slab_bytes)
            return std::nullopt;

        ColdBacking out;
        out.index_.assign(model.experts.size(), -1);
        int cold = 0;
        for (int layer = 0; layer < int(p.layers.size()); ++layer) {
            const auto& m = p.layers[layer];
            if (m.policy != RoutePolicy::Split || m.resident != resident || !m.valid())
                return std::nullopt;
            for (int id = 0; id < experts; ++id) {
                const int global = layer * experts + id;
                // slab_info checks both shapes and plane lengths. Match the
                // device's Split contract too: no padding or effective FWHT.
                const auto info = slab_info(model.experts[global]);
                if (!info || info->w1 != WeightCodec::MXFP4_OCP || info->w2 != info->w1 ||
                    info->flags || info->w2off != side_bytes || info->bytes != slab_bytes)
                    return std::nullopt;

                const int slot = m.slots[id];
                if (slot == -1) {
                    out.index_[global] = cold++;
                    continue;
                }
                const int pos = layer * resident + slot;
                const auto& dest = p.pool[pos];
                if (dest.occupant != global || dest.capacity != slab_bytes ||
                    dest.offset != uint64_t(pos) * slab_bytes) return std::nullopt;
            }
        }
        // valid() guarantees unique, in-range slots, not a full inverse.
        // Reject holes and check the complete budget before the first read.
        if (size_t(cold) + p.pool.size() != model.experts.size() || uint64_t(cold) > ceiling / slab_bytes)
            return std::nullopt;

        out.slabs_.reserve(cold);
        for (size_t g = 0; g < out.index_.size(); ++g) {
            if (out.index_[g] < 0) continue;
            auto slab = prepare_expert(model.experts[g]);
            if (!slab) return std::nullopt;
            out.slabs_.push_back(std::move(*slab));
        }
        return out;
    } catch (const std::bad_alloc&) {
        return std::nullopt;
    }

    uint64_t bytes() const noexcept { return uint64_t(slabs_.size()) * slab_bytes; }

    // The layer is an MoE ordinal, not a storage ID. No source reads on lookup.
    const ExpertSlab* lookup(int layer, int id) const noexcept {
        if (layer < 0 || size_t(layer) >= index_.size() / experts || id < 0 || id >= experts)
            return nullptr;
        const int i = index_[layer * experts + id];
        return i < 0 ? nullptr : &slabs_[i];
    }
};

} // namespace strata::nemochonk::nano
