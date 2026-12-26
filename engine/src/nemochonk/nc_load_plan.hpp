#pragma once

#include "nc_model_plan.hpp"

namespace strata::nemochonk {

// Inspect an immutable target file (any suffix), GGUF shard set or
// safetensors model directory. A storage plan does not authorize execution.
std::shared_ptr<const ModelPlan> load_model_plan(const std::string& path, std::string& err);

}  // namespace strata::nemochonk
