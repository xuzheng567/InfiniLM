#pragma once

#include <cstddef>
#include <cstdint>

namespace infinilm::models::gemma4_unified::metax {

int rotate(void *values, const int64_t *positions, size_t tokens, size_t heads,
           size_t head_dim, size_t rotary_dim, float theta, void *stream);
int mask(void *scores, size_t rows, size_t query_count, size_t key_count,
         size_t query_start, size_t key_start, size_t window,
         const int32_t *vision_blocks, void *stream);
int attention_softmax(const void *scores, void *probabilities, size_t rows,
                      size_t columns, void *stream);
int rms_norm(const void *input, const void *weight, void *output,
             size_t rows, size_t width, float epsilon, void *stream);
int cast_to_bf16(const float *values, void *output, size_t count, void *stream);
int project_image_patches(const void *patches, const void *weight, const void *bias,
                          float *product, void *output, size_t rows, size_t input_width,
                          size_t output_width, void *stream);
int add_image_positions(void *values, const int64_t *positions, const void *table,
                        size_t num_patches, size_t width, size_t table_rows, void *stream);
int geglu(void *gate, const void *up, size_t count, void *stream);
int residual_add_scale(void *hidden, const void *residual, const void *scale,
                       size_t count, void *stream);
int softcap(void *logits, size_t count, float cap, void *stream);

} // namespace infinilm::models::gemma4_unified::metax
