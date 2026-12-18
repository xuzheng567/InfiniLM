# References for Gemma 4 Unified adaptation

- Authoritative task: user-supplied `2026秋季推理赛题.pdf`, dated 2026-11-12,
  especially sections 1, 9-17. No runtime operator-level CPU fallback; independent
  encoder-free model; mainline-reviewable implementation and device verification.
- Official model/config/weight metadata:
  https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d
  Used for config dimensions, layer schedule, exact checkpoint keys/shapes and
  checksums. Weight and tokenizer files are not committed.
- Transformers 5.10.1 was the eager BF16 reference used for C550 text and media parity.
  The reference implementation is in
  `src/transformers/models/gemma4_unified/modeling_gemma4_unified.py` and
  `src/transformers/modeling_rope_utils.py`.
  https://github.com/huggingface/transformers/tree/v5.10.1/src/transformers/models/gemma4_unified
- The organizer's `gemma4_eval_package` provides 20 text prompts, three images,
  two audio files, SHA-256 verification and the OpenAI-compatible test scripts.
  It supplies fixed test inputs and the HTTP acceptance procedure. Transformers
  supplies the independently generated token IDs and scores. The package's
  media scripts count request errors. The separate parity harness compares
  token IDs and hashes the processor's values and positions.
- The checkpoint's Transformers processor supplies patch and waveform-frame
  preprocessing. Input audio is decoded with SoundFile 0.13.1, mixed to one
  channel and resampled with SoXR 0.5.0.post1 in the validation environment.
  Native MetaX performs the learned projections, normalizations and attention.
- Transformers main reference inspected during the initial metadata work:
  `src/transformers/models/gemma4_unified/modeling_gemma4_unified.py`,
  https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py
  Classes: Gemma4UnifiedTextAttention, Gemma4UnifiedTextDecoderLayer,
  Gemma4UnifiedVisionEmbedder, Gemma4UnifiedMultimodalEmbedder.
  Used to identify K/V sharing, normalization, projection and mask semantics.
  Its source snapshot is retained in the initial session evidence.
- The model-local C550 RoPE implementation follows Transformers
  `apply_rotary_pos_emb` and proportional RoPE with input/output
  `[tokens, heads, head_dim]` in BF16 and int64 positions. The native attention
  path composes the same GQA grouping, causal/window masking, scale 1 and
  softmax as `Gemma4UnifiedTextAttention`. The final logits apply the
  BF16 `cap * tanh(logits / cap)` sequence from the reference forward.
  The implementation uses device kernels for these steps without copying
  reference source or adding public operator APIs.
- The C550 build used the existing contest MetaX profile as a reference for
  ABI, include paths, Python dependencies, and operator selection. The text
  path builds against published InfiniCore `78bdc993` and its pinned
  RT/CCL/Ops source with the native MetaX provider.
- The fused single-token GEGLU follows InfiniOps `GeluTanhApprox` in
  `src/native/cuda/ops/gelutanh_infinilm/kernel.cuh` and preserves the BF16
  rounding before multiplication. Codex implemented the model-specific
  path and measured it with the published BF16 weights.
- The fused decode residual update follows the BF16 paths in InfiniOps
  `src/native/cuda/ops/add/kernel.cuh` and `src/native/cuda/ops/mul/kernel.cuh`.
  It preserves the BF16 sum before multiplication by the checkpoint layer
  scalar. Codex implemented and validated the C550 kernel.
- The model-local attention softmax follows the FP32 normalization and
  BF16 output conversion in Transformers 5.10.1's eager attention.
  The image patch projection follows its linear layer's rounding order
  using MetaX BLAS FP32 accumulation and device-side bias addition before
  the BF16 conversion. Codex isolated both differences on C500 with
  identical token prefixes and independent tensor readbacks.
- Gemma4 Unified RMSNorm applies the FP32 inverse RMS before the FP32
  weight and converts the result to BF16. RoPE multiplies the position
  by the computed FP32 inverse frequency before the sine and cosine,
  following Gemma4UnifiedTextRotaryEmbedding.
- Codex developed the config, native text and media forward, device kernels, probes and
  parity tests with user direction. Shell/SSH, Git, Docker, Python, curl, C++17,
  repository `scripts/format.py`, clang-format and Ruff were used.
  A manually signed honor code remains a separate submission prerequisite;
  this file does not represent a user signature or final submission.
