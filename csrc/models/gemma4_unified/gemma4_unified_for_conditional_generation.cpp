#ifdef INFINILM_GEMMA4_UNIFIED_METAX

#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/dense.hpp"
#include "../models_registry.hpp"
#include "gemma4_unified_checkpoint.hpp"
#include "gemma4_unified_metax.hpp"

#include <base/flash_attn_varlen_func.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {
namespace {
using runtime::DataType;
using runtime::Device;
using runtime::Runtime;
using runtime::Shape;
using runtime::Tensor;
using namespace infini::ops;

constexpr auto bf16 = DataType::kBFloat16;
constexpr auto metax_device = Device::Type::kMetax;
constexpr size_t query_tile = 128;
constexpr size_t linked_flash_attention = 16;

void check_launch(int status, const char *operation) {
    if (status != 0) {
        throw std::runtime_error(std::string("Gemma4Unified MetaX ") + operation + " failed with error " + std::to_string(status));
    }
}

template <class Op, class... Args>
void submit(Runtime &runtime, const Args &...args) {
    execution::submit<Op>(runtime, execution::RecordingPolicy::DeviceOnly,
                          Op::DefaultConfig(metax_device), args...);
}

Tensor linear(Runtime &runtime, const Tensor &input, const Tensor &weight) {
    return layers::linear::dense_projection(runtime, input, weight, std::nullopt);
}

Tensor norm(Runtime &runtime, const Tensor &input, const Tensor &weight, float epsilon) {
    auto output = Tensor::empty(runtime, input->shape(), bf16);
    submit<RmsNorm>(runtime, input, weight, epsilon, output);
    return output;
}

Tensor layer_norm(Runtime &runtime, const Tensor &input, const Tensor &weight, const Tensor &bias) {
    auto output = Tensor::empty(runtime, input->shape(), bf16);
    submit<LayerNorm>(runtime, input, weight, std::optional<Tensor>{bias}, 1e-5f, output);
    return output;
}

Tensor media_bf16(Runtime &runtime, const Tensor &input) {
    if (!input || input->device() != runtime.device() || !input->is_contiguous()
        || input->ndim() != 2 || input->numel() == 0) {
        throw std::invalid_argument("Gemma4Unified media values must be a contiguous matrix on the MetaX device");
    }
    if (input->dtype() == bf16) {
        return input;
    }
    if (input->dtype() != DataType::kFloat32) {
        throw std::invalid_argument("Gemma4Unified media values must be float32 or BF16");
    }
    auto output = Tensor::empty(runtime, input->shape(), bf16);
    check_launch(metax::cast_to_bf16(reinterpret_cast<const float *>(input->data()), output->data(),
                                     input->numel(), runtime.stream()),
                 "media cast");
    return output;
}

struct ImageProjection {
    Tensor patch_norm_weight, patch_norm_bias, patch_weight, patch_bias;
    Tensor embed_norm_weight, embed_norm_bias, position_table, position_norm_weight, position_norm_bias;
    Tensor output_weight, output_norm;
    float epsilon{};

    Tensor forward(Runtime &runtime, const InfinilmModel::MediaInput &media) const {
        auto pixels = media_bf16(runtime, media.values);
        if (!media.positions || !*media.positions || pixels->size(1) != patch_weight->size(1)) {
            throw std::invalid_argument("Gemma4Unified image patch width or positions are invalid");
        }
        const auto &xy = *media.positions;
        if (xy->device() != runtime.device() || xy->dtype() != DataType::kInt64
            || !xy->is_contiguous() || xy->shape() != Shape{pixels->size(0), 2}) {
            throw std::invalid_argument("Gemma4Unified positions must be int64 XY pairs on the MetaX device");
        }
        auto hidden = layer_norm(runtime, pixels, patch_norm_weight, patch_norm_bias);
        hidden = layers::linear::dense_projection(runtime, hidden, patch_weight, patch_bias);
        hidden = layer_norm(runtime, hidden, embed_norm_weight, embed_norm_bias);
        check_launch(metax::add_image_positions(hidden->data(), reinterpret_cast<const int64_t *>(xy->data()),
                                                position_table->data(), hidden->size(0), hidden->size(1),
                                                position_table->size(0), runtime.stream()),
                     "factorized image positions");
        hidden = layer_norm(runtime, hidden, position_norm_weight, position_norm_bias);
        return linear(runtime, norm(runtime, hidden, output_norm, epsilon), output_weight);
    }
};

struct AudioProjection {
    Tensor weight, unit_norm;
    float epsilon{};

    Tensor forward(Runtime &runtime, const InfinilmModel::MediaInput &media) const {
        auto frames = media_bf16(runtime, media.values);
        if (media.positions || frames->size(1) != weight->size(1)) {
            throw std::invalid_argument("Gemma4Unified audio frames have invalid width or positions");
        }
        return linear(runtime, norm(runtime, frames, unit_norm, epsilon), weight);
    }
};

struct VisionMask {
    std::vector<std::pair<size_t, size_t>> spans;
    Tensor block_ids;
};

Tensor gemm(Runtime &runtime, const Tensor &a, const Tensor &b, const Shape &shape, bool transpose_b) {
    auto output = Tensor::empty(runtime, shape, bf16);
    submit<Gemm>(runtime, a, b, std::optional<Tensor>{}, std::optional<float>{},
                 std::optional<float>{}, std::optional<int>{},
                 std::optional<int>{transpose_b ? 1 : 0}, output);
    return output;
}

struct DecoderLayer {
    AttentionConfig attention;
    Tensor input_norm, post_attention_norm, pre_mlp_norm, post_mlp_norm;
    Tensor query, key, value, attention_output, query_norm, key_norm, unit_value_norm;
    Tensor gate, up, down, scalar;
};

void rotate(Runtime &runtime, Tensor &values, const Tensor &positions,
            const AttentionConfig &config) {
    check_launch(metax::rotate(values->data(), reinterpret_cast<const int64_t *>(positions->data()),
                               values->size(0), values->size(1), config.head_dim,
                               config.rotary_dim, static_cast<float>(config.rope_theta), runtime.stream()),
                 "rotary embedding");
}

Tensor attend(Runtime &runtime, const DecoderLayer &layer, const Tensor &input,
              const Tensor &positions, const Tensor &cache, size_t past, size_t window,
              size_t query_heads, float epsilon, const VisionMask &vision,
              const Tensor &prefill_offsets) {
    const auto &config = layer.attention;
    const size_t tokens = input->size(0);
    const size_t dim = config.head_dim;
    const size_t kv_heads = config.kv_heads;
    const size_t groups = query_heads / kv_heads;
    auto q_proj = linear(runtime, input, layer.query)->view({tokens, query_heads, dim});
    auto k_proj = linear(runtime, input, layer.key)->view({tokens, kv_heads, dim});
    auto v_proj = config.key_equals_value
                    ? k_proj
                    : linear(runtime, input, layer.value)->view({tokens, kv_heads, dim});
    auto query = norm(runtime, q_proj, layer.query_norm, epsilon);
    auto key = norm(runtime, k_proj, layer.key_norm, epsilon);
    auto value = norm(runtime, v_proj, layer.unit_value_norm, epsilon);
    rotate(runtime, query, positions, config);
    rotate(runtime, key, positions, config);

    auto cached_key = cache->narrow({{0, 0, 1}})->squeeze(0)->squeeze(0);
    auto cached_value = cache->narrow({{0, 1, 1}})->squeeze(0)->squeeze(0);
    cached_key->narrow({{1, past, tokens}})->copy_from(runtime, key->permute({1, 0, 2}));
    cached_value->narrow({{1, past, tokens}})->copy_from(runtime, value->permute({1, 0, 2}));

    auto context = Tensor::empty(runtime, {tokens, query_heads, dim}, bf16);
    if (prefill_offsets && dim == 256) {
        Config flash_config;
        flash_config.set_implementation_index(linked_flash_attention);
        const std::vector<int64_t> flash_window{
            window ? static_cast<int64_t>(window - 1) : -1, window ? 0 : -1};
        execution::submit<FlashAttnVarlenFunc>(
            runtime, execution::RecordingPolicy::DeviceOnly, flash_config,
            query, key, value, prefill_offsets, prefill_offsets,
            std::optional<Tensor>{}, std::optional<Tensor>{},
            static_cast<int64_t>(tokens), static_cast<int64_t>(tokens),
            0.0, std::optional<double>{1.0}, true, flash_window, 0.0, false, false,
            context, std::optional<Tensor>{}, std::optional<Tensor>{});
        return linear(runtime, context->view({tokens, query_heads * dim}), layer.attention_output);
    }

    for (size_t start = 0; start < tokens; start += query_tile) {
        const size_t count = std::min(query_tile, tokens - start);
        const size_t query_start = past + start;
        size_t key_start = window && query_start >= window ? query_start - window + 1 : 0;
        size_t key_end = query_start + count;
        for (const auto &[begin, end] : vision.spans) {
            if (begin < query_start + count && query_start < end) {
                key_start = std::min(key_start, begin);
                key_end = std::max(key_end, end);
            }
        }
        const size_t key_count = key_end - key_start;
        auto q = query->narrow({{0, start, count}})->permute({1, 0, 2})->contiguous(runtime)->view({kv_heads, groups * count, dim});
        auto k = cached_key->narrow({{1, key_start, key_count}});
        auto v = cached_value->narrow({{1, key_start, key_count}});
        auto scores = gemm(runtime, q, k, {kv_heads, groups * count, key_count}, true);
        check_launch(metax::mask(scores->data(), query_heads * count, count, key_count,
                                 query_start, key_start, window,
                                 vision.block_ids ? reinterpret_cast<const int32_t *>(vision.block_ids->data()) : nullptr,
                                 runtime.stream()),
                     "causal attention mask");
        auto probabilities = Tensor::empty(runtime, scores->shape(), bf16);
        submit<Softmax>(runtime, scores, int64_t{-1}, std::optional<DataType>{}, probabilities);
        auto tile = gemm(runtime, probabilities, v, {kv_heads, groups * count, dim}, false)
                        ->view({query_heads, count, dim})
                        ->permute({1, 0, 2});
        context->narrow({{0, start, count}})->copy_from(runtime, tile);
    }
    return linear(runtime, context->view({tokens, query_heads * dim}), layer.attention_output);
}

class Gemma4UnifiedForConditionalGeneration final : public InfinilmModel {
public:
    Gemma4UnifiedForConditionalGeneration(Runtime &runtime, std::shared_ptr<config::ModelConfig> config,
                                          const engine::distributed::RankInfo &rank,
                                          backends::AttentionBackend backend, const layers::moe::EPConfig &)
        : config_(config->get_config_json()) {
        validate_runtime_construction(config, runtime, rank);
        if (runtime.device().type() != metax_device || rank.world_size != 1
            || backend != backends::AttentionBackend::STATIC_ATTN
            || config->get_kv_quant_scheme() != quantization::KVQuantAlgo::NONE) {
            throw std::invalid_argument("Gemma4Unified text requires one MetaX device, static attention and BF16 KV");
        }
        model_config_ = std::move(config);
        const auto flash_implementations = FlashAttnVarlenFunc::active_implementation_indices(metax_device);
        has_linked_flash_ = std::find(flash_implementations.begin(), flash_implementations.end(),
                                      linked_flash_attention)
                         != flash_implementations.end();
        const auto &text = config_.json().at("text_config");
        query_heads_ = text.at("num_attention_heads");
        context_length_ = text.at("max_position_embeddings");
        window_ = text.at("sliding_window");
        epsilon_ = text.at("rms_norm_eps");
        softcap_ = text.at("final_logit_softcapping");
        pad_token_id_ = text.at("pad_token_id");
        bidirectional_vision_ = text.value("use_bidirectional_attention", std::string{}) == "vision";
        for (const auto &[name, shape] : checkpoint_shapes(config_)) {
            bind_weight(name, weights::Weight(runtime, shape, bf16));
        }
        const auto weight = [&](const std::string &name) { return local_weights_.at(name).tensor(); };
        embedding_ = weight("model.language_model.embed_tokens.weight");
        final_norm_ = weight("model.language_model.norm.weight");
        const auto vision_weight = [&](const char *name) { return weight(std::string("model.vision_embedder.") + name); };
        auto image_output_weight = weight("model.embed_vision.embedding_projection.weight");
        auto image_output_norm = Tensor::empty(runtime, {image_output_weight->size(1)}, bf16);
        submit<Fill>(runtime, image_output_norm, 1.0, image_output_norm);
        image_ = {
            vision_weight("patch_ln1.weight"),
            vision_weight("patch_ln1.bias"),
            vision_weight("patch_dense.weight"),
            vision_weight("patch_dense.bias"),
            vision_weight("patch_ln2.weight"),
            vision_weight("patch_ln2.bias"),
            vision_weight("pos_embedding"),
            vision_weight("pos_norm.weight"),
            vision_weight("pos_norm.bias"),
            image_output_weight,
            image_output_norm,
            config_.json().at("vision_config").at("rms_norm_eps").get<float>(),
        };
        auto audio_weight = weight("model.embed_audio.embedding_projection.weight");
        auto audio_norm = Tensor::empty(runtime, {audio_weight->size(1)}, bf16);
        submit<Fill>(runtime, audio_norm, 1.0, audio_norm);
        audio_ = {audio_weight, audio_norm, config_.json().at("audio_config").at("rms_norm_eps").get<float>()};
        embedding_scale_ = Tensor::empty(runtime, {1}, bf16);
        submit<Fill>(runtime, embedding_scale_, std::sqrt(static_cast<double>(config_.hidden_size())), embedding_scale_);

        std::map<size_t, Tensor> unit_norm;
        for (size_t i = 0; i < config_.num_layers(); ++i) {
            const auto attention = config_.attention(i);
            auto &ones = unit_norm[attention.head_dim];
            if (!ones) {
                ones = Tensor::empty(runtime, {attention.head_dim}, bf16);
                submit<Fill>(runtime, ones, 1.0, ones);
            }
            const auto prefix = "model.language_model.layers." + std::to_string(i) + ".";
            layers_.push_back({
                attention,
                weight(prefix + "input_layernorm.weight"),
                weight(prefix + "post_attention_layernorm.weight"),
                weight(prefix + "pre_feedforward_layernorm.weight"),
                weight(prefix + "post_feedforward_layernorm.weight"),
                weight(prefix + "self_attn.q_proj.weight"),
                weight(prefix + "self_attn.k_proj.weight"),
                attention.key_equals_value ? Tensor{} : weight(prefix + "self_attn.v_proj.weight"),
                weight(prefix + "self_attn.o_proj.weight"),
                weight(prefix + "self_attn.q_norm.weight"),
                weight(prefix + "self_attn.k_norm.weight"),
                ones,
                weight(prefix + "mlp.gate_proj.weight"),
                weight(prefix + "mlp.up_proj.weight"),
                weight(prefix + "mlp.down_proj.weight"),
                weight(prefix + "layer_scalar"),
            });
        }
    }

    void reset_cache(const cache::CacheConfig *cache_config, global_state::ForwardContext &fc,
                     backends::AttentionBackend backend, const engine::distributed::RankInfo &rank) override {
        auto &runtime = fc.require_runtime();
        cache::validate_cache_runtime(runtime, rank);
        cache::validate_backend_cache_config(cache_config, backend);
        if (!cache_config) {
            fc.kv_cache_vec.clear();
            cache_config_.reset();
            return;
        }
        const auto *geometry = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
        if (!geometry || geometry->max_batch_size() != 1 || geometry->max_cache_len() == 0
            || geometry->max_cache_len() > context_length_) {
            throw std::invalid_argument("Gemma4Unified needs an explicit static cache length and batch size 1");
        }
        std::vector<Tensor> caches;
        for (const auto &layer : layers_) {
            const auto &attn = layer.attention;
            auto tensor = Tensor::empty(runtime, {2, 1, attn.kv_heads, geometry->max_cache_len(), attn.head_dim}, bf16);
            runtime.setDeviceMemoryAsync(tensor->data(), 0, tensor->nbytes(), runtime.stream());
            caches.push_back(std::move(tensor));
        }
        auto next_config = cache_config->unique_copy();
        fc.kv_cache_vec = std::move(caches);
        cache_config_ = std::move(next_config);
    }

    Output forward(const Input &input, global_state::ForwardContext &fc) const override {
        auto &runtime = fc.require_runtime();
        runtime.assertOwnerThread();
        if (runtime.device().type() != metax_device || runtime.isGraphRecording()
            || !input.input_ids || !input.position_ids || input.pixel_values || input.image_bound
            || input.tgt_sizes || input.image_grid_thw || input.visual_token_ranges
            || fc.kv_cache_vec.size() != layers_.size()) {
            throw std::invalid_argument("Gemma4Unified requires eager MetaX inputs, position IDs and a static cache");
        }
        const auto &ids = *input.input_ids;
        const auto &positions = *input.position_ids;
        if (!ids || !positions || ids->ndim() != 2 || ids->size(0) != 1 || ids->size(1) == 0
            || !ids->is_contiguous() || (ids->dtype() != DataType::kInt64 && ids->dtype() != DataType::kInt32)
            || positions->dtype() != DataType::kInt64 || positions->device() != runtime.device()
            || positions->numel() != ids->numel() || !positions->is_contiguous()) {
            throw std::invalid_argument("Gemma4Unified supports one nonempty token sequence with contiguous int64 positions");
        }
        const size_t tokens = ids->size(1);
        const auto past = fc.attn_metadata.first_past_sequence_length;
        const auto total = fc.attn_metadata.first_total_sequence_length;
        const size_t capacity = fc.kv_cache_vec.front()->size(3);
        if (!past || !total || *past > capacity || tokens > capacity - *past
            || *total != *past + tokens
            || (fc.attn_metadata.static_decode_host
                && !fc.attn_metadata.static_decode_host->identity_rows)) {
            throw std::invalid_argument("Gemma4Unified received invalid static KV metadata");
        }
        auto text_ids = ids->view({tokens});
        VisionMask vision;
        if (!input.media_inputs.empty()) {
            if (*past != 0) {
                throw std::invalid_argument("Gemma4Unified requires complete media prefill");
            }
            text_ids = Tensor::empty(runtime, {tokens}, ids->dtype());
            text_ids->copy_from(runtime, ids->view({tokens}));
            size_t previous_end = 0;
            for (const auto &media : input.media_inputs) {
                const bool image = media.modality == "image";
                if ((!image && media.modality != "audio") || media.start < previous_end || media.end > tokens
                    || media.end <= media.start || !media.values || media.values->ndim() != 2
                    || media.end - media.start != media.values->size(0)) {
                    throw std::invalid_argument("Gemma4Unified media span, values or type are invalid");
                }
                previous_end = media.end;
                auto span_ids = text_ids->narrow({{0, media.start, media.end - media.start}});
                submit<Fill>(runtime, span_ids, static_cast<double>(pad_token_id_), span_ids);
                if (image && bidirectional_vision_) {
                    if (!vision.spans.empty() && vision.spans.back().second == media.start) {
                        vision.spans.back().second = media.end;
                    } else {
                        vision.spans.emplace_back(media.start, media.end);
                    }
                }
            }
        }
        if (!vision.spans.empty()) {
            std::vector<int32_t> block_ids(tokens, -1);
            for (size_t i = 0; i < vision.spans.size(); ++i) {
                const auto [begin, end] = vision.spans[i];
                std::fill(block_ids.begin() + begin, block_ids.begin() + end, static_cast<int32_t>(i));
            }
            vision.block_ids = Tensor::empty(runtime, {tokens}, DataType::kInt32);
            runtime.memcpyH2D(vision.block_ids->data(), block_ids.data(), vision.block_ids->nbytes(), false);
        }
        Tensor prefill_offsets;
        if (has_linked_flash_ && *past == 0 && tokens > 1 && vision.spans.empty()) {
            const int32_t offsets[] = {0, static_cast<int32_t>(tokens)};
            prefill_offsets = Tensor::empty(runtime, {2}, DataType::kInt32);
            runtime.memcpyH2D(prefill_offsets->data(), offsets, sizeof(offsets), false);
        }
        auto hidden = Tensor::empty(runtime, {tokens, config_.hidden_size()}, bf16);
        submit<Embedding>(runtime, text_ids, embedding_, hidden);
        submit<Mul>(runtime, hidden, embedding_scale_, hidden);
        for (const auto &media : input.media_inputs) {
            auto projected = media.modality == "image" ? image_.forward(runtime, media) : audio_.forward(runtime, media);
            hidden->narrow({{0, media.start, media.end - media.start}})->copy_from(runtime, projected);
        }
        const bool decode = *past > 0 && tokens == 1;
        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto &layer = layers_[i];
            auto attention_input = norm(runtime, hidden, layer.input_norm, epsilon_);
            auto attention = attend(runtime, layer, attention_input, positions, fc.kv_cache_vec[i],
                                    *past, layer.attention.sliding ? window_ : 0, query_heads_, epsilon_,
                                    vision, prefill_offsets);
            attention = norm(runtime, attention, layer.post_attention_norm, epsilon_);
            submit<Add>(runtime, hidden, attention, hidden);

            auto mlp_input = norm(runtime, hidden, layer.pre_mlp_norm, epsilon_);
            auto gate = linear(runtime, mlp_input, layer.gate);
            auto up = linear(runtime, mlp_input, layer.up);
            if (decode) {
                check_launch(metax::geglu(gate->data(), up->data(), gate->numel(), runtime.stream()), "GEGLU");
            } else {
                submit<Gelu>(runtime, gate, std::string("tanh"), gate);
                submit<Mul>(runtime, gate, up, gate);
            }
            auto mlp = norm(runtime, linear(runtime, gate, layer.down), layer.post_mlp_norm, epsilon_);
            if (decode) {
                check_launch(metax::residual_add_scale(hidden->data(), mlp->data(), layer.scalar->data(),
                                                       hidden->numel(), runtime.stream()),
                             "residual add and layer scale");
            } else {
                submit<Add>(runtime, hidden, mlp, hidden);
                submit<Mul>(runtime, hidden, layer.scalar, hidden);
            }
        }
        hidden = norm(runtime, hidden, final_norm_, epsilon_);
        auto logits_input = input.sample_all_positions ? hidden : hidden->narrow({{0, tokens - 1, 1}});
        // Use the same allocation as the token embedding for the tied LM head.
        auto logits = linear(runtime, logits_input, embedding_);
        check_launch(metax::softcap(logits->data(), logits->numel(), softcap_, runtime.stream()), "logits softcap");
        return {logits->unsqueeze(0), hidden->unsqueeze(0)};
    }

private:
    Gemma4UnifiedConfig config_;
    size_t query_heads_{}, context_length_{}, window_{};
    float epsilon_{}, softcap_{};
    int64_t pad_token_id_{};
    bool bidirectional_vision_{}, has_linked_flash_{};
    std::vector<DecoderLayer> layers_;
    Tensor embedding_, final_norm_, embedding_scale_;
    ImageProjection image_;
    AudioProjection audio_;
};

std::shared_ptr<config::ModelConfig> create_config(std::shared_ptr<config::ModelConfig> config) {
    (void)Gemma4UnifiedConfig(config->get_config_json());
    return config;
}

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(gemma4_unified, Gemma4UnifiedForConditionalGeneration, create_config);
} // namespace
} // namespace infinilm::models::gemma4_unified

#endif
