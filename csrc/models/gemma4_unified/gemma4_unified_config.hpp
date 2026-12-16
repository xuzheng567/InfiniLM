#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace infinilm::models::gemma4_unified {

// Host-side metadata only. Runtime tensors must remain on the selected device.
struct AttentionConfig {
    bool sliding;
    size_t head_dim;
    size_t kv_heads;
    size_t rotary_dim;
    double rope_theta;
    bool key_equals_value;
};

class Gemma4UnifiedConfig {
public:
    explicit Gemma4UnifiedConfig(const nlohmann::json &config);
    AttentionConfig attention(size_t layer) const;
    const nlohmann::json &json() const { return config_; }
    size_t hidden_size() const;
    size_t num_layers() const;

private:
    nlohmann::json config_;
    std::vector<AttentionConfig> attention_;
};

} // namespace infinilm::models::gemma4_unified
