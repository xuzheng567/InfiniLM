# Gemma 4 Unified tests

These tests cover host-side config and checkpoint metadata, plus generation
through the native MetaX text path.

Build the native probe from the repository root (requires a C++17 compiler and
the `third_party/json` submodule):

```bash
g++ -std=c++17 -Wall -Wextra -Werror \
  -I. -Ithird_party/json/single_include \
  csrc/models/gemma4_unified/gemma4_unified_config.cpp \
  csrc/models/gemma4_unified/gemma4_unified_checkpoint.cpp \
  test/models/gemma4_unified/metadata_probe.cpp -o /tmp/gemma4_metadata_probe
export GEMMA4_METADATA_PROBE=/tmp/gemma4_metadata_probe
export GEMMA4_CONFIG=/path/to/gemma-4-12B-it/config.json
export GEMMA4_CHECKPOINT_HEADER=/path/to/checkpoint_header.json
python -m unittest discover -s test/models/gemma4_unified -p 'test_*.py' -v
```

`checkpoint_header.json` is the JSON header extracted from safetensors: read the
first eight bytes as little-endian unsigned header length, then read that many
bytes as UTF-8 JSON. No weights are required for these tests. A passing schema
test does not validate checkpoint data, device loading, or remapping into a model.

Metadata tests use the published 48-layer, 677-tensor checkpoint geometry and
deliberately corrupt keys, shapes and dtypes.

After building the text model as described in
[`docs/gemma4-unified-bringup.md`](../../../docs/gemma4-unified-bringup.md),
run the greedy comparison on C550:

```bash
INFINI_OPS_TRACE_CALLS=1 PYTHONPATH=python \
  python test/models/gemma4_unified/test_text_infer.py \
  --model /path/to/gemma-4-12B-it --reference reference-tokens.json \
  --output candidate-tokens.json
```

The reference JSON contains a list of objects with `prompt`, `input_ids`
and `generated_ids`. Generate the IDs with Transformers 5.10.1, eager
BF16, greedy decoding, and the same pinned checkpoint. The comparison
uses those exact input IDs and fails unless all generated IDs match.
