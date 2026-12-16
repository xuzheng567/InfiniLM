# References for Gemma 4 Unified adaptation

- Authoritative task: user-supplied `2026秋季推理赛题.pdf`, dated 2026-11-12,
  especially sections 1, 9-17. No runtime operator-level CPU fallback; independent
  encoder-free model; mainline-reviewable implementation and device verification.
- Official model/config/weight metadata:
  https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d
  Used for config dimensions, layer schedule, exact checkpoint keys/shapes and
  checksums. Weight and tokenizer files are not committed.
- Transformers reference inspected 2026-12-16:
  `src/transformers/models/gemma4_unified/modeling_gemma4_unified.py`,
  https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py
  Classes: Gemma4UnifiedTextAttention, Gemma4UnifiedTextDecoderLayer,
  Gemma4UnifiedVisionEmbedder, Gemma4UnifiedMultimodalEmbedder.
  Used to identify K/V sharing, normalization, projection and mask semantics.
  Moving main is not yet a frozen inference reference. Its source snapshot is
  retained in external session evidence; freeze a reference commit before parity tests.
- Codex generated the config/schema implementation, native probe and negative
  tests with user direction. Shell/SSH, Git, Docker, Python, curl, C++17,
  repository `scripts/format.py`, clang-format and Ruff were used.
  A manually signed honor code remains a separate submission prerequisite;
  this file does not represent a user signature or final submission.
