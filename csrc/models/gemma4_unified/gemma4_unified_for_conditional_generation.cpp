#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../runtime/custom_types.h"
#include "../models_registry.hpp"
#include "gemma4_unified_checkpoint.hpp"

#include <base/flash_attn_varlen_func.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>

namespace infinilm::models::gemma4_unified {
namespace {
using runtime::DataType;
using runtime::Device;
using runtime::Runtime;
using runtime::Shape;
using runtime::Tensor;
using namespace infini::ops;

constexpr auto bf16 = DataType::kBFloat16;
constexpr auto fp32 = DataType::kFloat32;
constexpr size_t query_tile = 128;

#ifdef INFINILM_GEMMA4_UNIFIED_PACKED_GATE_UP
constexpr bool pack_decode_gate_up = true;
#else
constexpr bool pack_decode_gate_up = false;
#endif

template <class Op, class... Args>
void submit(Runtime &runtime, const Args &...args) {
    execution::submit<Op>(runtime, execution::RecordingPolicy::DeviceOnly,
                          Op::DefaultConfig(runtime.device().type()), args...);
}

// Word offsets follow the native storage order used for tensor transfers.
size_t low_word_offset(size_t bytes) {
    const uint16_t one = 1;
    return *reinterpret_cast<const unsigned char *>(&one) == 1 ? 0 : bytes - sizeof(uint16_t);
}

const size_t fp32_high_word = sizeof(uint16_t) - low_word_offset(sizeof(float));

// Retain the allocation while device operators consume a strided view.
Tensor word_view(const Tensor &tensor, size_t byte_offset, size_t count, size_t stride, DataType type) {
    auto *data = const_cast<std::byte *>(tensor->data());
    return Tensor::strided_from_blob(data + byte_offset, {count}, {static_cast<ptrdiff_t>(stride)},
                                     type, tensor->device(), std::make_shared<Tensor>(tensor));
}

Tensor bf16_indices(Runtime &runtime, const Tensor &source, size_t byte_offset, size_t stride) {
    const size_t count = source->numel();
    auto indices = Tensor::empty(runtime, {count}, DataType::kInt64);
    submit<Fill>(runtime, indices, 0.0, indices);
    auto low_words = word_view(indices, low_word_offset(sizeof(int64_t)), count,
                               sizeof(int64_t) / sizeof(uint16_t), DataType::kUInt16);
    submit<Copy>(runtime, word_view(source, byte_offset, count, stride, DataType::kUInt16), true, low_words);
    return indices;
}

Tensor rounding_bias(Runtime &runtime) {
    std::vector<uint32_t> biases(1 << 16);
    for (uint32_t upper = 0; upper < biases.size(); ++upper) {
        // The rounding carry preserves infinities and keeps NaNs from wrapping.
        const auto magnitude = upper & 0x7fffU;
        if (magnitude == 0x7f80U) {
            biases[upper] = 0xffffU;
        } else if (magnitude > 0x7f80U) {
            const auto quiet_nan = (upper & 0x8000U) | 0x7fc0U;
            biases[upper] = (quiet_nan - upper) << 16;
        } else {
            biases[upper] = 0x7fffU + (upper & 1U);
        }
    }
    auto result = Tensor::empty(runtime, {biases.size()}, DataType::kUInt32);
    runtime.memcpyH2D(result->data(), biases.data(), result->nbytes(), false);
    return result;
}

Tensor widen_bf16(Runtime &runtime, const Tensor &input) {
    auto source = input->contiguous(runtime);
    auto output = Tensor::empty(runtime, input->shape(), fp32);
    const size_t count = input->numel();
    auto words = word_view(output, 0, count, 1, DataType::kUInt32);
    submit<Fill>(runtime, words, 0.0, words);
    auto high_words = word_view(output, fp32_high_word, count, 2, DataType::kUInt16);
    submit<Copy>(runtime, word_view(source, 0, count, 1, DataType::kUInt16), true, high_words);
    return output;
}

Tensor round_to_bf16(Runtime &runtime, const Tensor &input, const Tensor &bias_table) {
    const size_t count = input->numel();
    auto indices = bf16_indices(runtime, input, fp32_high_word, 2);
    auto adjustment = Tensor::empty(runtime, {count}, DataType::kUInt32);
    submit<Take>(runtime, bias_table, indices, adjustment);
    auto rounded = Tensor::empty(runtime, {count}, DataType::kUInt32);
    submit<Add>(runtime, word_view(input, 0, count, 1, DataType::kUInt32), adjustment, rounded);
    auto output = Tensor::empty(runtime, input->shape(), bf16);
    auto bits = word_view(output, 0, count, 1, DataType::kUInt16);
    submit<Copy>(runtime, word_view(rounded, fp32_high_word, count, 2, DataType::kUInt16), true, bits);
    return output;
}

Tensor softcap_table(Runtime &runtime, float cap) {
    // The scalar function is defined for every BF16 encoding. Its table
    // depends only on the model configuration, never on a request or weights.
    std::vector<bf16_t> values(1 << 16);
    for (size_t i = 0; i < values.size(); ++i) {
        const auto x = _bf16_to_f32(bf16_t{static_cast<uint16_t>(i)});
        const auto scaled = _bf16_to_f32(_f32_to_bf16(x / cap));
        const auto limited = _bf16_to_f32(_f32_to_bf16(std::tanh(scaled)));
        values[i] = _f32_to_bf16(limited * cap);
    }
    auto table = Tensor::empty(runtime, {values.size()}, bf16);
    runtime.memcpyH2D(table->data(), values.data(), table->nbytes(), false);
    return table;
}

Tensor linear(Runtime &runtime, const Tensor &input, const Tensor &weight) {
    return layers::linear::dense_projection(runtime, input, weight, std::nullopt);
}

Tensor pad_projection_columns(Runtime &runtime, const Tensor &matrix) {
    constexpr size_t column_alignment = 8;
    const size_t columns = matrix->size(1);
    const size_t padded_columns = columns + column_alignment - columns % column_alignment;
    auto padded = Tensor::empty(runtime, {matrix->size(0), padded_columns}, bf16);
    submit<Fill>(runtime, padded, 0.0, padded);
    submit<Copy>(runtime, matrix, true, padded->narrow({{1, 0, columns}}));
    return padded;
}

Tensor norm(Runtime &runtime, const Tensor &input, const Tensor &weight, float epsilon) {
    static const auto config = [] {
        RmsNormConfig ordered(RmsNormConfig::Mode::NormalizeThenScale);
        ordered.set_implementation_index(Config::kAutomaticImplementation);
        return ordered;
    }();
    auto output = Tensor::empty(runtime, input->shape(), bf16);
    execution::submit<RmsNorm>(runtime, execution::RecordingPolicy::DeviceOnly,
                               config, input, weight, epsilon, output);
    return output;
}

Tensor layer_norm(Runtime &runtime, const Tensor &input, const Tensor &weight, const Tensor &bias) {
    auto output = Tensor::empty(runtime, input->shape(), bf16);
    submit<LayerNorm>(runtime, input, weight, std::optional<Tensor>{bias}, 1e-5f, output);
    return output;
}

Tensor media_bf16(Runtime &runtime, const Tensor &input, const Tensor &bias_table) {
    if (!input || input->device() != runtime.device() || !input->is_contiguous()
        || input->ndim() != 2 || input->numel() == 0) {
        throw std::invalid_argument("Gemma4Unified media values must be a contiguous matrix on the model device");
    }
    if (input->dtype() == bf16) {
        return input;
    }
    if (input->dtype() != DataType::kFloat32) {
        throw std::invalid_argument("Gemma4Unified media values must be float32 or BF16");
    }
    return round_to_bf16(runtime, input, bias_table);
}

void add_image_positions(Runtime &runtime, const Tensor &hidden, const Tensor &xy, const Tensor &table) {
    auto positions = Tensor::empty(runtime, {2, hidden->size(0), hidden->size(1)}, bf16);
    // Initialize missing coordinates to contribute zero to the position sum.
    submit<Fill>(runtime, positions, 0.0, positions);
    for (size_t axis = 0; axis < 2; ++axis) {
        auto indices = xy->narrow({{1, axis, 1}})->squeeze(1);
        auto weights = table->narrow({{1, axis, 1}})->squeeze(1);
        auto output = positions->narrow({{0, axis, 1}})->squeeze(0);
        submit<Embedding>(runtime, indices, weights, output);
    }
    auto x = positions->narrow({{0, 0, 1}})->squeeze(0);
    auto y = positions->narrow({{0, 1, 1}})->squeeze(0);
    // Round the sum of the position embeddings to BF16 before adding the hidden state.
    submit<Add>(runtime, x, y, x);
    submit<Add>(runtime, hidden, x, hidden);
}

struct ImageProjection {
    Tensor patch_norm_weight, patch_norm_bias, patch_weight, patch_bias;
    Tensor embed_norm_weight, embed_norm_bias, position_table, position_norm_weight, position_norm_bias;
    Tensor output_weight, output_norm;
    float epsilon{};

    Tensor forward(Runtime &runtime, const InfinilmModel::MediaInput &media, const Tensor &bias_table) const {
        auto pixels = media_bf16(runtime, media.values, bias_table);
        if (!media.positions || !*media.positions || pixels->size(1) != patch_weight->size(1)) {
            throw std::invalid_argument("Gemma4Unified image patch width or positions are invalid");
        }
        const auto &xy = *media.positions;
        if (xy->device() != runtime.device() || xy->dtype() != DataType::kInt64
            || !xy->is_contiguous() || xy->shape() != Shape{pixels->size(0), 2}) {
            throw std::invalid_argument("Gemma4Unified positions must be int64 XY pairs on the model device");
        }
        auto hidden = layer_norm(runtime, pixels, patch_norm_weight, patch_norm_bias);
        // Append a constant feature so the bias is included before the BF16 write.
        auto patches = pad_projection_columns(runtime, hidden);
        auto weights = pad_projection_columns(runtime, patch_weight);
        const size_t bias_column = patches->size(1) - 1;
        auto constant = patches->narrow({{1, bias_column, 1}});
        submit<Fill>(runtime, constant, 1.0, constant);
        submit<Copy>(runtime, patch_bias->unsqueeze(1), true, weights->narrow({{1, bias_column, 1}}));
        hidden = linear(runtime, patches, weights);
        hidden = layer_norm(runtime, hidden, embed_norm_weight, embed_norm_bias);
        add_image_positions(runtime, hidden, xy, position_table);
        hidden = layer_norm(runtime, hidden, position_norm_weight, position_norm_bias);
        return linear(runtime, norm(runtime, hidden, output_norm, epsilon), output_weight);
    }
};

struct AudioProjection {
    Tensor weight, unit_norm;
    float epsilon{};

    Tensor forward(Runtime &runtime, const InfinilmModel::MediaInput &media, const Tensor &bias_table) const {
        auto frames = media_bf16(runtime, media.values, bias_table);
        if (media.positions || frames->size(1) != weight->size(1)) {
            throw std::invalid_argument("Gemma4Unified audio frames have invalid width or positions");
        }
        return linear(runtime, norm(runtime, frames, unit_norm, epsilon), weight);
    }
};

using ImageSpans = std::vector<std::pair<size_t, size_t>>;

void mask_attention(Runtime &runtime, const Tensor &scores, size_t query_count, size_t query_start,
                    size_t key_start, size_t window, const ImageSpans &images) {
    const size_t key_count = scores->shape().back();
    const size_t offset = query_start - key_start;
    if (query_count == 1 && key_count == offset + 1 && (!window || key_count <= window)) {
        return;
    }
    const Shape shape{query_count, key_count};
    auto negative = Tensor::empty(runtime, shape, bf16);
    auto mask = Tensor::empty(runtime, shape, bf16);
    const auto diagonal = static_cast<int64_t>(offset);
    submit<Fill>(runtime, negative, -std::numeric_limits<double>::infinity(), negative);
    submit<Triu>(runtime, negative, diagonal + 1, mask);
    if (window && offset + query_count > window) {
        auto expired = Tensor::empty(runtime, shape, bf16);
        submit<Tril>(runtime, negative, diagonal - static_cast<int64_t>(window), expired);
        submit<Add>(runtime, mask, expired, mask);
    }
    for (const auto &[begin, end] : images) {
        const auto query_begin = std::max(begin, query_start);
        const auto query_end = std::min(end, query_start + query_count);
        if (query_begin < query_end) {
            const auto key_begin = std::max(begin, key_start);
            const auto key_end = std::min(end, key_start + key_count);
            auto same_image = mask->narrow({{0, query_begin - query_start, query_end - query_begin},
                                            {1, key_begin - key_start, key_end - key_begin}});
            submit<Fill>(runtime, same_image, 0.0, same_image);
        }
    }
    auto heads = scores->view({scores->numel() / (query_count * key_count), query_count, key_count});
    submit<Add>(runtime, heads, mask, heads);
}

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
    Tensor gate, up, gate_up, down, scalar;
};

void rotate(Runtime &runtime, Tensor &values, const Tensor &positions,
            const AttentionConfig &config) {
    submit<RotaryEmbeddingFromTheta>(runtime, positions->view({values->size(0)}), values,
                                      static_cast<int64_t>(config.rotary_dim),
                                      static_cast<float>(config.rope_theta));
}

Tensor attend(Runtime &runtime, const DecoderLayer &layer, const Tensor &input,
              const Tensor &positions, const Tensor &cache, size_t past, size_t window,
              size_t query_heads, float epsilon, const ImageSpans &images, const Tensor &bias_table,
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
        const std::vector<int64_t> flash_window{
            window ? static_cast<int64_t>(window - 1) : -1, window ? 0 : -1};
        const auto config = Config::Automatic();
        const auto arguments = std::make_tuple(
            query, key, value, prefill_offsets, prefill_offsets,
            std::optional<Tensor>{}, std::optional<Tensor>{},
            static_cast<int64_t>(tokens), static_cast<int64_t>(tokens),
            0.0, std::optional<double>{1.0}, true, flash_window, 0.0, false, false,
            context, std::optional<Tensor>{}, std::optional<Tensor>{});
        const auto try_flash = [&](const auto &...args) {
            if (!FlashAttnVarlenFunc::CanMake(config, execution::detail::view(args)...)) {
                return false;
            }
            execution::submit<FlashAttnVarlenFunc>(runtime, execution::RecordingPolicy::DeviceOnly,
                                                   config, args...);
            return true;
        };
        if (std::apply(try_flash, arguments)) {
            return linear(runtime, context->view({tokens, query_heads * dim}), layer.attention_output);
        }
    }

    for (size_t start = 0; start < tokens; start += query_tile) {
        const size_t count = std::min(query_tile, tokens - start);
        const size_t query_start = past + start;
        size_t key_start = window && query_start >= window ? query_start - window + 1 : 0;
        size_t key_end = query_start + count;
        for (const auto &[begin, end] : images) {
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
        mask_attention(runtime, scores, count, query_start, key_start, window, images);
        auto scores_fp32 = widen_bf16(runtime, scores);
        auto probabilities_fp32 = Tensor::empty(runtime, scores->shape(), fp32);
        submit<Softmax>(runtime, scores_fp32, int64_t{-1}, std::optional<DataType>{}, probabilities_fp32);
        auto probabilities = round_to_bf16(runtime, probabilities_fp32, bias_table);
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
        if (runtime.device().type() == Device::Type::kCpu || rank.world_size != 1
            || backend != backends::AttentionBackend::STATIC_ATTN
            || config->get_kv_quant_scheme() != quantization::KVQuantAlgo::NONE) {
            throw std::invalid_argument("Gemma4Unified text requires one accelerator, static attention and BF16 KV");
        }
        model_config_ = std::move(config);
#ifdef INFINILM_GEMMA4_UNIFIED_LINKED_FLASH
        use_varlen_attention_ = !FlashAttnVarlenFunc::active_implementation_indices(runtime.device().type()).empty();
#endif
        const auto &text = config_.json().at("text_config");
        query_heads_ = text.at("num_attention_heads");
        context_length_ = text.at("max_position_embeddings");
        window_ = text.at("sliding_window");
        epsilon_ = text.at("rms_norm_eps");
        softcap_ = softcap_table(runtime, text.at("final_logit_softcapping").get<float>());
        rounding_bias_ = rounding_bias(runtime);
        pad_token_id_ = text.at("pad_token_id");
        bidirectional_vision_ = text.value("use_bidirectional_attention", std::string{}) == "vision";
        auto shapes = checkpoint_shapes(config_);
        std::vector<Tensor> gate_up_weights(config_.num_layers());
        if constexpr (pack_decode_gate_up) {
            const auto intermediate = text.at("intermediate_size").get<size_t>();
            for (size_t i = 0; i < config_.num_layers(); ++i) {
                const auto prefix = "model.language_model.layers." + std::to_string(i) + ".mlp.";
                auto packed = Tensor::empty_parameter(runtime, {2 * intermediate, config_.hidden_size()}, bf16);
                // The checkpoint loader writes each original key into its slice of the packed allocation.
                const auto gate = prefix + "gate_proj.weight";
                const auto up = prefix + "up_proj.weight";
                bind_weight(gate, weights::Weight(packed->narrow({{0, 0, intermediate}})));
                bind_weight(up, weights::Weight(packed->narrow({{0, intermediate, intermediate}})));
                shapes.erase(gate);
                shapes.erase(up);
                gate_up_weights[i] = std::move(packed);
            }
        }
        for (const auto &[name, shape] : shapes) {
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
                std::move(gate_up_weights[i]),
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
        if (runtime.device().type() == Device::Type::kCpu || runtime.isGraphRecording()
            || !input.input_ids || !input.position_ids || input.pixel_values || input.image_bound
            || input.tgt_sizes || input.image_grid_thw || input.visual_token_ranges
            || fc.kv_cache_vec.size() != layers_.size()) {
            throw std::invalid_argument("Gemma4Unified requires eager device inputs, position IDs and a static cache");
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
        ImageSpans images;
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
                    if (!images.empty() && images.back().second == media.start) {
                        images.back().second = media.end;
                    } else {
                        images.emplace_back(media.start, media.end);
                    }
                }
            }
        }
        Tensor prefill_offsets;
        if (use_varlen_attention_ && *past == 0 && tokens > 1 && images.empty()) {
            const int32_t offsets[] = {0, static_cast<int32_t>(tokens)};
            prefill_offsets = Tensor::empty(runtime, {2}, DataType::kInt32);
            runtime.memcpyH2D(prefill_offsets->data(), offsets, sizeof(offsets), false);
        }
        auto hidden = Tensor::empty(runtime, {tokens, config_.hidden_size()}, bf16);
        submit<Embedding>(runtime, text_ids, embedding_, hidden);
        submit<Mul>(runtime, hidden, embedding_scale_, hidden);
        for (const auto &media : input.media_inputs) {
            auto projected = media.modality == "image"
                ? image_.forward(runtime, media, rounding_bias_)
                : audio_.forward(runtime, media, rounding_bias_);
            hidden->narrow({{0, media.start, media.end - media.start}})->copy_from(runtime, projected);
        }
        const bool decode = tokens == 1 && *past != 0;
        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto &layer = layers_[i];
            auto attention_input = norm(runtime, hidden, layer.input_norm, epsilon_);
            auto attention = attend(runtime, layer, attention_input, positions, fc.kv_cache_vec[i],
                                    *past, layer.attention.sliding ? window_ : 0, query_heads_, epsilon_, images,
                                    rounding_bias_, prefill_offsets);
            attention = norm(runtime, attention, layer.post_attention_norm, epsilon_);
            submit<Add>(runtime, hidden, attention, hidden);

            auto mlp_input = norm(runtime, hidden, layer.pre_mlp_norm, epsilon_);
            Tensor gate, up;
            if (decode && pack_decode_gate_up) {
                const auto width = layer.gate->size(0);
                auto packed = linear(runtime, mlp_input, layer.gate_up)->view({2, width});
                gate = packed->narrow({{0, 0, 1}});
                up = packed->narrow({{0, 1, 1}});
            } else {
                gate = linear(runtime, mlp_input, layer.gate);
                up = linear(runtime, mlp_input, layer.up);
            }
            if (decode) {
                submit<GeluTanhMul>(runtime, gate, up);
            } else {
                submit<Gelu>(runtime, gate, std::string("tanh"), gate);
                submit<Mul>(runtime, gate, up, gate);
            }
            auto mlp = norm(runtime, linear(runtime, gate, layer.down), layer.post_mlp_norm, epsilon_);
            if (decode) {
                submit<AddThenScale>(runtime, hidden, mlp, layer.scalar);
            } else {
                submit<Add>(runtime, hidden, mlp, hidden);
                submit<Mul>(runtime, hidden, layer.scalar, hidden);
            }
        }
        hidden = norm(runtime, hidden, final_norm_, epsilon_);
        auto logits_input = input.sample_all_positions ? hidden : hidden->narrow({{0, tokens - 1, 1}});
        // Use the same allocation as the token embedding for the tied LM head.
        auto logits = linear(runtime, logits_input, embedding_);
        auto indices = bf16_indices(runtime, logits, 0, 1);
        auto capped = Tensor::empty(runtime, logits->shape(), bf16);
        submit<Take>(runtime, softcap_, indices, capped->view({capped->numel()}));
        return {capped->unsqueeze(0), hidden->unsqueeze(0)};
    }

private:
    Gemma4UnifiedConfig config_;
    size_t query_heads_{}, context_length_{}, window_{};
    float epsilon_{};
    int64_t pad_token_id_{};
    bool bidirectional_vision_{}, use_varlen_attention_{};
    std::vector<DecoderLayer> layers_;
    Tensor embedding_, final_norm_, embedding_scale_, softcap_, rounding_bias_;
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
