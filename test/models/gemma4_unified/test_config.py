"""Run against the compiled C++ metadata probe, without loading runtime tensors."""

import copy
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class ConfigProbeMixin:
    @classmethod
    def setUpClass(cls):
        if not all(
            os.environ.get(key) for key in ("GEMMA4_METADATA_PROBE", "GEMMA4_CONFIG")
        ):
            raise unittest.SkipTest(
                "Set GEMMA4_METADATA_PROBE and GEMMA4_CONFIG for native metadata tests"
            )
        cls.probe = os.environ["GEMMA4_METADATA_PROBE"]
        cls.config = json.loads(Path(os.environ["GEMMA4_CONFIG"]).read_text())

    def run_probe(self, config, header=None):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            config_path.write_text(json.dumps(config))
            command = [self.probe, str(config_path)]
            if header is not None:
                header_path = Path(directory) / "header.json"
                header_path.write_text(json.dumps(header))
                command.append(str(header_path))
            return subprocess.run(command, capture_output=True, text=True)


class ConfigTest(ConfigProbeMixin, unittest.TestCase):
    def test_published_geometry(self):
        result = self.run_probe(self.config)
        self.assertEqual(result.returncode, 0, result.stderr)
        metadata = json.loads(result.stdout)
        self.assertEqual(metadata["tensor_count"], 677)
        self.assertEqual(len(metadata["layers"]), 48)
        for index, layer in enumerate(metadata["layers"]):
            sliding = index % 6 != 5
            self.assertEqual(layer["sliding"], sliding)
            self.assertEqual(layer["head_dim"], 256 if sliding else 512)
            self.assertEqual(layer["kv_heads"], 8 if sliding else 1)
            self.assertEqual(layer["rotary_dim"], 256 if sliding else 128)
            self.assertEqual(layer["key_equals_value"], not sliding)

    def test_reject_invalid_contracts(self):
        changes = [
            ("model_type", "gemma4"),
            ("text_config.model_type", "gemma4_text"),
            ("text_config.enable_moe_block", True),
            ("text_config.attention_bias", True),
            ("text_config.final_logit_softcapping", 0.0),
            ("dtype", "float32"),
            ("text_config.hidden_size_per_layer_input", 256),
            ("text_config.layer_types", ["sliding_attention"]),
            ("text_config.num_global_key_value_heads", 3),
            ("text_config.num_hidden_layers", -1),
            ("text_config.rope_parameters.full_attention.partial_rotary_factor", 0.1),
            ("vision_config.model_type", "siglip"),
            ("audio_config.output_proj_dims", 512),
        ]
        for path, value in changes:
            with self.subTest(path=path):
                config = copy.deepcopy(self.config)
                node = config
                keys = path.split(".")
                for key in keys[:-1]:
                    node = node[key]
                node[keys[-1]] = value
                self.assertNotEqual(self.run_probe(config).returncode, 0)


if __name__ == "__main__":
    unittest.main()
