#include "gemma4_unified_checkpoint.hpp"
#include <stdexcept>

namespace infinilm::models::gemma4_unified {
CheckpointShapes checkpoint_shapes(const Gemma4UnifiedConfig &config) {
    const auto &text = config.json().at("text_config");
    const auto &vision = config.json().at("vision_config");
    const auto &audio = config.json().at("audio_config");
    const size_t hidden = config.hidden_size();
    const size_t intermediate = text.at("intermediate_size");
    const size_t heads = text.at("num_attention_heads");
    const size_t patch = vision.at("model_patch_size");
    const size_t patch_dim = patch * patch * 3;
    const size_t mm = vision.at("mm_embed_dim");
    CheckpointShapes shapes;
    shapes["model.language_model.embed_tokens.weight"] = {text.at("vocab_size").get<size_t>(), hidden};
    shapes["model.language_model.norm.weight"] = {hidden};
    shapes["model.embed_audio.embedding_projection.weight"] = {hidden, audio.at("output_proj_dims").get<size_t>()};
    shapes["model.embed_vision.embedding_projection.weight"] = {hidden, mm};
    shapes["model.vision_embedder.patch_dense.weight"] = {mm, patch_dim};
    shapes["model.vision_embedder.patch_dense.bias"] = {mm};
    shapes["model.vision_embedder.pos_embedding"] = {vision.at("mm_posemb_size").get<size_t>(), 2, mm};
    for (const auto &name : {"patch_ln1", "patch_ln2", "pos_norm"}) {
        const size_t dim = std::string(name) == "patch_ln1" ? patch_dim : mm;
        shapes["model.vision_embedder." + std::string(name) + ".weight"] = {dim};
        shapes["model.vision_embedder." + std::string(name) + ".bias"] = {dim};
    }
    for (size_t i = 0; i < config.num_layers(); ++i) {
        const std::string prefix = "model.language_model.layers." + std::to_string(i) + ".";
        const auto attn = config.attention(i);
        for (const auto &name : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"}) {
            shapes[prefix + name + ".weight"] = {hidden};
        }
        shapes[prefix + "layer_scalar"] = {1};
        shapes[prefix + "mlp.gate_proj.weight"] = {intermediate, hidden};
        shapes[prefix + "mlp.up_proj.weight"] = {intermediate, hidden};
        shapes[prefix + "mlp.down_proj.weight"] = {hidden, intermediate};
        shapes[prefix + "self_attn.q_norm.weight"] = {attn.head_dim};
        shapes[prefix + "self_attn.k_norm.weight"] = {attn.head_dim};
        shapes[prefix + "self_attn.q_proj.weight"] = {heads * attn.head_dim, hidden};
        shapes[prefix + "self_attn.k_proj.weight"] = {attn.kv_heads * attn.head_dim, hidden};
        if (!attn.key_equals_value) {
            shapes[prefix + "self_attn.v_proj.weight"] = {attn.kv_heads * attn.head_dim, hidden};
        }
        shapes[prefix + "self_attn.o_proj.weight"] = {hidden, heads * attn.head_dim};
    }
    return shapes;
}

void validate_checkpoint_header(const Gemma4UnifiedConfig &config, const nlohmann::json &header) {
    auto expected = checkpoint_shapes(config);
    for (auto it = header.begin(); it != header.end(); ++it) {
        if (it.key() == "__metadata__") {
            continue;
        }
        auto shape = expected.find(it.key());
        if (shape == expected.end()) {
            throw std::invalid_argument("Gemma4Unified unexpected checkpoint key: " + it.key());
        }
        if (it.value().at("shape").get<std::vector<size_t>>() != shape->second) {
            throw std::invalid_argument("Gemma4Unified checkpoint shape mismatch: " + it.key());
        }
        const std::string dtype = it.value().at("dtype");
        if (dtype != "BF16") {
            throw std::invalid_argument("Gemma4Unified unsupported checkpoint dtype: " + it.key());
        }
        expected.erase(shape);
    }
    if (!expected.empty()) {
        throw std::invalid_argument("Gemma4Unified missing checkpoint key: " + expected.begin()->first);
    }
}
} // namespace infinilm::models::gemma4_unified
