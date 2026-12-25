// Immutable source weights. Request state, device placement and learned hotness
// are not part of the storage plan. A successful import is not execution approval.
#pragma once

#include "nc_weight_view.hpp"
#include <string>
#include <unordered_map>

namespace strata::nemochonk {

struct ModelPlan {
    std::vector<int> layer_ids;
    std::vector<int> moe_ids;
    int experts_per_layer = 0;
    std::unordered_map<std::string, TensorView> tensors;
    std::vector<ExpertView> experts;  // MoE ordinal, then expert ordinal
    std::vector<float> routing_prior; // unmodified source prior, empty if not supplied

    const TensorView* find(const std::string& name) const {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const ExpertView* expert(int slot, int ordinal) const {
        if (slot < 0 || size_t(slot) >= moe_ids.size() ||
            ordinal < 0 || ordinal >= experts_per_layer) return nullptr;
        const size_t index = size_t(slot) * size_t(experts_per_layer) + size_t(ordinal);
        return index < experts.size() ? &experts[index] : nullptr;
    }
};

}  // namespace strata::nemochonk
