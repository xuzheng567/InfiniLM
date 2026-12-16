# Gemma 4 Unified on MetaX C550

## Status (2026-12-16)

Base: upstream/main `57f1252c9ae076e76ed76dcf35cd505979979fed`.
The independent `gemma4_unified` model supports eager BF16 text, local image
and local audio prefill with greedy decoding on one MetaX C550. Use one
request and an explicit static KV cache capacity. The model registers through
the existing registry and owns its per-layer KV dimensions.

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

The model and preflight schema preserve the published checkpoint keys:
`model.language_model.*`, `model.vision_embedder.*`, `model.embed_vision.*`,
`model.embed_audio.*`. It expects all 677 tensors and no extra `lm_head.weight`
or global-layer `v_proj.weight`. No random initialization of missing keys is allowed.

The Transformers main source inspected on this date nests patch projection
under `model.embed_vision` and its final projection under
`model.embed_vision.multimodal_embedder`, unlike the checkpoint's older naming.
The loader binds published keys directly and rejects unexpected keys. The
native load transaction checks each required tensor, and the LM head reads the
same device allocation as the input embedding. The media projections use the
same loading transaction and published checkpoint schema.

## Text validation on C550

Configure an InfiniOps provider for MetaX with native BF16 GEMM, RMSNorm,
embedding, GELU, add, multiply, fill, softmax, copy and argmax. Include native
LayerNorm for image inference. Use an `INFINI_OPS_OPS` selection that exposes
the other InfiniLM compile-time APIs as API-only entries where needed.
The development build selected the native
provider with `WITH_METAX=ON`, `WITH_CPU=OFF`, `WITH_TORCH=OFF` and
`WITH_LINKED=OFF`. With MACA 3.7 this requires the SDK cu-bridge and `mcr`
include directories when compiling InfiniOps without Torch.

Configure InfiniLM with `INFINI_ROOT` pointing at that prefix and `MACA_PATH`
pointing at the SDK:

```bash
xmake f -m release --cxx11-abi=1 --gemma4-unified-metax=y
xmake build _infinilm
xmake install infinilm_runtime
xmake install _infinilm
PYTHONPATH=python python examples/test_infer.py --device metax \
  --model /models/gemma-4-12B-it --prompt 'What is 7 plus 8?' \
  --top-k 1 --max-new-tokens 8
```

The text baseline uses native grouped GEMMs with bounded query tiles, an
on-device causal/sliding window mask and native softmax. The MetaX kernels
also evaluate proportional RoPE and the final BF16 tanh softcap on the
worker stream. There are no device-to-host transfers of model activations
or KV state in the model implementation.

The development run compares greedy token IDs against Transformers 5.10.1
in eager BF16 on C550. Use `test/models/gemma4_unified/test_text_infer.py`
with a JSON list of prompt strings, input IDs and reference output IDs.
The trace can be collected with `INFINI_OPS_TRACE_CALLS=1`.

## Media validation on C550

Install the `gemma4-audio` extra for audio. The API accepts the organizer's
server-local paths in `image_url` and `audio_url`. The checkpoint processor
produces the raw pixel patches, XY coordinates, and 640-sample mono frames.
The native model casts values to BF16, applies learned projection weights and
normalization, and replaces reserved positions in the text embedding on device.
The decoder permits bidirectional attention within each image block. Audio uses
the decoder's regular causal and sliding-window rules.

The organizer supplies `gemma4_eval_package`. Verify the assets with
`scripts/verify_assets.py --manifest assets/media_manifest.json`. Run the
three organizer correctness scripts against the OpenAI-compatible endpoint
namespace `/v1`. Separately run `test_image_infer.py` and `test_audio_infer.py`
under `test/models/gemma4_unified/` with the same assets and a Transformers
5.10.1 eager BF16 reference. These compare prompt tokens, media hashes, raw
greedy sequences, and scores replayed against the Transformers token history.

On the development C550, the organizer's text script passed 20/20 and the
three image and two audio requests completed. All five cases matched the
reference input token IDs and raw patch or frame hashes, including image
coordinates. The media outputs have these exact greedy prefixes and
matched-prefix argmax results:

| Organizer case | Common greedy prefix | Matched-prefix argmax agreement |
| --- | ---: | ---: |
| image-001 | 93 | 125 / 128 |
| image-002 | 49 | 124 / 128 |
| image-003 | 43 | 127 / 128 |
| audio-001 | 0 | 110 / 113 |
| audio-002 | 36 | 37 / 38 |

The first divergent step's Transformers score margin was at most 0.25 raw
logit units in all five cases. The Chinese WAV started with a tied reference
argmax and needs further work for transcript-level agreement. A separate
image/audio/image request matched all 16 greedy tokens. The text regression
matched all 20 short cases and the 1081-token sliding-window case.

## Implementation gates

1. Config and real-header schema validation, corruption rejection (passed).
2. Native GEMM, RMSNorm and GELU numerical smoke on C550 (passed).
3. Native text decoder, tied LM head, full safetensors loading and registration.
   Twenty fixed greedy prompts and one input beyond the sliding window matched
   Transformers token for token on the development C550.
4. Encoder-free image projection and block visibility. The HTTP and processor
   checks passed on .49. Strict media token agreement remains open.
5. Audio waveform projection and mixed-media dispatch. The HTTP and processor
   checks passed on .49. Strict media token agreement remains open.
6. Repeat the three-modality correctness and device placement checks on the
   organizer-supplied C550 server.
7. Only after all correctness gates, official fixed-input performance protocol:
   one warmup, three measured runs, median; generated tokens/s, TTFT, prefill and memory.

The initial dev image is `pzz-metax:contest20261203-maca37`, image ID
`sha256:69500241a1bde03a6f37cd6e174e753f82b38099f825af93b3e492cb8bf5eca2`.
Use a task-owned container/prefix/build and both MACA/CUDA visibility variables.
The development tests used physical GPU7. Organizer hardware validation and
the official performance procedure remain open.
