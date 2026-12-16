#pragma once
#include "gemma4_unified_config.hpp"
#include <map>

namespace infinilm::models::gemma4_unified {
using CheckpointShapes = std::map<std::string, std::vector<size_t>>;
// Canonical names preserve the published checkpoint namespace, including layer_scalar.
CheckpointShapes checkpoint_shapes(const Gemma4UnifiedConfig &config);
// Validate the safetensors header without tensor computations or device transfers.
void validate_checkpoint_header(const Gemma4UnifiedConfig &config, const nlohmann::json &header);
} // namespace infinilm::models::gemma4_unified
