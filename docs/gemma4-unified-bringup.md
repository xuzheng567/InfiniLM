# Gemma 4 Unified on MetaX C550

## Status (2026-12-16)

Base: upstream/main `57f1252c9ae076e76ed76dcf35cd505979979fed`.
Scope: independent `gemma4_unified`, not ordinary `gemma4`.
The config and safetensors schema preflight are implemented. Model registration,
device weight loading, forward, and all generation tests remain unimplemented.
The common factory, runtime, attention, and KV-cache semantics are unchanged.

Checkpoint: `google/gemma-4-12B-it`, revision
`43c9d014b231474fa7212dbb48a762566c2b255d`. Expected safetensors size:
23,919,549,408 bytes; SHA-256:
`5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d`.

## Model contracts

The published config, rather than a fixed 12B scale assumption, determines:

| Property | Sliding layers | Global layers |
| --- | --- | --- |
| Schedule | five per six-layer group | last per six-layer group |
| Q heads | 16 | 16 |
| KV heads | 8 | 1 |
| Head dimension | 256 | 512 |
| Rotary dimension | 256 | 128 (proportional RoPE) |
| RoPE theta | 10,000 | 1,000,000 |
| K/V projections | separate K and V | same raw K projection, separate normalization |
| Attention scale | 1 | 1 |

48 layers, hidden 3840, MLP 15360, context 262144, sliding window 1024,
GELU with tanh approximation, tied word embeddings, final logit softcap 30.
Each layer has four learned RMS normalizations and a checkpoint `layer_scalar`.
RMS weights multiply normalized activations directly (no implicit +1).
Global K and V share the raw projection, not the final normalized/RoPE tensors.
The image visibility mask must preserve bidirectional vision blocks and causal
text behavior; it cannot be reduced to an ordinary causal mask for all tokens.

Vision is encoder-free: 6912-wide raw merged patches -> LayerNorm -> linear
3840 -> LayerNorm -> factorized 2D position addition -> LayerNorm -> unscaled
RMSNorm -> linear into decoder embeddings. Audio uses 640-sample waveform
blocks -> unscaled RMSNorm -> linear 3840. These are device operations; CPU
preprocessing cannot absorb learned projection or normalization computations.

## Checkpoint namespace

The preflight schema preserves the actual checkpoint keys:
`model.language_model.*`, `model.vision_embedder.*`, `model.embed_vision.*`,
`model.embed_audio.*`. It expects all 677 tensors and no extra `lm_head.weight`
or global-layer `v_proj.weight`. No random initialization of missing keys is allowed.

The Transformers main source inspected on this date nests patch projection
under `model.embed_vision` and its final projection under
`model.embed_vision.multimodal_embedder`, unlike the checkpoint's older naming.
Future device modules should bind the published checkpoint namespace directly,
or implement a documented bijective remap. Do not infer weight names solely
from a moving reference source branch.

## Implementation gates

1. Config and real-header schema validation, corruption rejection (implemented).
2. Device RMSNorm, GELU, embedding scaling, projection, local/global attention
   and proportional RoPE comparisons on small tensors against pinned reference.
3. Native text decoder, tied LM head, full safetensors loading and registration;
   at least 20 fixed greedy prompts matching reference, cache/prefill/decode parity.
4. Encoder-free image projection, exact processor and visibility semantics;
   single/multiple-image correctness and text-only regression.
5. Audio waveform projection and multimodal dispatch; audio-length and mixed
   input correctness, text-only regression.
6. Trace/placement assertions proving no operator-level CPU fallback throughout
   all three modalities. Repeat on organizer-supplied C550 server.
7. Only after all correctness gates, official fixed-input performance protocol:
   one warmup, three measured runs, median; generated tokens/s, TTFT, prefill and memory.

The initial dev image is `pzz-metax:contest20261203-maca37`, image ID
`sha256:69500241a1bde03a6f37cd6e174e753f82b38099f825af93b3e492cb8bf5eca2`.
Use a task-owned container/prefix/build and both MACA/CUDA visibility variables.
The Torch BF16 matmul probe on physical GPU7 passed; this alone does not qualify
InfiniLM or any model operator. Dependencies must be rebuilt for this base;
another task's installed InfiniLM/InfiniCore prefix must not be reused.
