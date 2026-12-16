#include "gemma4_unified_config.hpp"
#include <cmath>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {
namespace {
void require(bool condition, const std::string &message) {
    if (!condition) {
        throw std::invalid_argument("Gemma4Unified: " + message);
    }
}
size_t positive(const nlohmann::json &j, const char *key) {
    const auto &v = j.at(key);
    require(v.is_number_integer() && v.get<int64_t>() > 0, std::string(key) + " must be positive");
    return v.get<size_t>();
}
} // namespace

Gemma4UnifiedConfig::Gemma4UnifiedConfig(const nlohmann::json &config) : config_(config) {
    require(config.at("model_type") == "gemma4_unified", "incorrect model_type");
    const auto &text = config.at("text_config");
    require(text.at("model_type") == "gemma4_unified_text", "incorrect text model_type");
    require(!text.value("enable_moe_block", false), "MoE is not a Unified path");
    require(text.value("hidden_size_per_layer_input", 0) == 0, "PLE is not a Unified path");
    require(text.value("num_kv_shared_layers", 0) == 0, "KV sharing is not yet supported");
    require(!text.value("use_double_wide_mlp", false), "double-wide MLP is not yet supported");
    require(!text.value("attention_bias", false), "attention bias is not supported by this checkpoint schema");
    require(config.at("dtype") == "bfloat16", "only the published BF16 checkpoint schema is supported");
    positive(text, "hidden_size");
    positive(text, "intermediate_size");
    positive(text, "vocab_size");
    positive(text, "max_position_embeddings");
    positive(text, "sliding_window");
    const size_t layers = positive(text, "num_hidden_layers");
    const size_t heads = positive(text, "num_attention_heads");
    require(text.at("layer_types").size() == layers, "layer_types length differs from layer count");
    require(text.at("hidden_activation") == "gelu_pytorch_tanh", "unsupported activation");
    require(config.at("tie_word_embeddings").get<bool>() && text.at("tie_word_embeddings").get<bool>(), "expected tied embeddings");
    const auto epsilon = text.at("rms_norm_eps").get<float>();
    const auto softcap = text.at("final_logit_softcapping").get<float>();
    require(std::isfinite(epsilon) && epsilon > 0, "RMS epsilon must be finite and positive");
    require(std::isfinite(softcap) && softcap > 0, "logit softcap must be finite and positive");
    for (size_t i = 0; i < layers; ++i) {
        const std::string type = text.at("layer_types").at(i);
        require(type == "sliding_attention" || type == "full_attention", "unknown attention type");
        const bool sliding = type == "sliding_attention";
        const size_t dim = positive(text, sliding ? "head_dim" : "global_head_dim");
        require(dim % 2 == 0, "head dimension must be even");
        const size_t kv = positive(text, sliding ? "num_key_value_heads" : "num_global_key_value_heads");
        require(heads % kv == 0, "query heads must be divisible by KV heads");
        const auto &rope = text.at("rope_parameters").at(type);
        require(rope.at("rope_type") == (sliding ? "default" : "proportional"), "unsupported RoPE type");
        const double factor = rope.value("partial_rotary_factor", 1.0);
        const double rotary = dim * factor;
        require(std::isfinite(factor) && factor > 0 && factor <= 1 && rotary == std::floor(rotary), "invalid rotary fraction");
        const size_t rotary_dim = static_cast<size_t>(rotary);
        require(rotary_dim > 0 && rotary_dim % 2 == 0, "rotary dimension must be positive and even");
        const double theta = rope.at("rope_theta");
        require(std::isfinite(theta) && theta > 0, "invalid RoPE theta");
        attention_.push_back({sliding, dim, kv, rotary_dim, theta, !sliding && text.value("attention_k_eq_v", false)});
    }
    const auto &vision = config.at("vision_config");
    const auto &audio = config.at("audio_config");
    require(vision.at("model_type") == "gemma4_unified_vision", "independent vision towers are unsupported");
    require(audio.at("model_type") == "gemma4_unified_audio", "independent audio towers are unsupported");
    for (const auto *key : {"model_patch_size", "mm_embed_dim", "mm_posemb_size", "output_proj_dims"}) {
        positive(vision, key);
    }
    require(vision.at("mm_embed_dim") == vision.at("output_proj_dims"), "vision projection dimensions disagree");
    require(audio.at("audio_samples_per_token") == audio.at("output_proj_dims"), "audio waveform projection dimensions disagree");
    positive(audio, "output_proj_dims");
}

AttentionConfig Gemma4UnifiedConfig::attention(size_t layer) const { return attention_.at(layer); }
size_t Gemma4UnifiedConfig::hidden_size() const { return config_.at("text_config").at("hidden_size").get<size_t>(); }
size_t Gemma4UnifiedConfig::num_layers() const { return attention_.size(); }
} // namespace infinilm::models::gemma4_unified
