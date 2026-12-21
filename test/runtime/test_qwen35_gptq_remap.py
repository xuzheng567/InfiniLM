"""Bit-preserving GPTQ QKV checkpoint remapping, using native CPU tensors."""

import ctypes
import unittest

import numpy as np
from infinilm import _core as core
from infinilm.modeling_utils import _remap_qwen3_5


class GPTQRemapTest(unittest.TestCase):
    config = {
        "text_config": {
            "linear_key_head_dim": 8,
            "linear_num_key_heads": 1,
            "linear_value_head_dim": 16,
            "linear_num_value_heads": 2,
        },
        "quantization_config": {"quant_method": "gptq", "bits": 4},
    }
    prefix = "model.language_model.layers.0.linear_attn."

    def native(self, array):
        array = np.ascontiguousarray(array)
        dtype = core.float16 if array.dtype == np.float16 else core.int32
        return core.from_blob(
            array.ctypes.data, list(array.shape), dtype=dtype, device="cpu", owner=array
        )

    def test_packed_columns_and_shared_k_indices_across_shards(self):
        for suffix, shape, dtype, factor in (
            ("qweight", (4, 48), np.int32, 1),
            ("qzeros", (1, 6), np.int32, 8),
            ("scales", (1, 48), np.float16, 1),
            ("g_idx", (32,), np.int32, 1),
        ):
            with self.subTest(suffix=suffix):
                array = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
                source = self.native(array)
                # A single component can occur in its own safetensors shard.
                result = _remap_qwen3_5(
                    {self.prefix + "in_proj_qkv." + suffix: source},
                    self.config,
                    defer_tie=True,
                )
                self.assertEqual(len(result), 3)
                for name, start, size in (("q", 0, 8), ("k", 8, 8), ("v", 16, 32)):
                    part = result[self.prefix + f"in_proj_{name}.{suffix}"]
                    expected = (
                        array
                        if suffix == "g_idx"
                        else array[:, start // factor : (start + size) // factor]
                    )
                    self.assertEqual(tuple(part.shape), expected.shape)
                    self.assertEqual(
                        ctypes.string_at(part.data_ptr(), expected.nbytes),
                        expected.tobytes(),
                    )
                    if suffix == "g_idx":
                        self.assertIs(part, source)

    def test_rejects_bad_shape_and_collision(self):
        key = self.prefix + "in_proj_qkv.qweight"
        with self.assertRaisesRegex(ValueError, "output shape"):
            _remap_qwen3_5({key: self.native(np.zeros((4, 47), np.int32))}, self.config)
        source = self.native(np.zeros((4, 48), np.int32))
        with self.assertRaisesRegex(ValueError, "collision"):
            _remap_qwen3_5(
                {key: source, self.prefix + "in_proj_q.qweight": source}, self.config
            )


if __name__ == "__main__":
    unittest.main()
