"""Validate the real published safetensors header, including deliberate corruption."""

import copy
import json
import os
import unittest
from pathlib import Path

from test_config import ConfigProbeMixin


class CheckpointTest(ConfigProbeMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not os.environ.get("GEMMA4_CHECKPOINT_HEADER"):
            raise unittest.SkipTest(
                "Set GEMMA4_CHECKPOINT_HEADER to the published safetensors header"
            )
        cls.header = json.loads(
            Path(os.environ["GEMMA4_CHECKPOINT_HEADER"]).read_text()
        )

    def test_real_checkpoint(self):
        result = self.run_probe(self.config, self.header)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_corrupt_checkpoint(self):
        key = "model.language_model.layers.5.self_attn.k_proj.weight"
        for corruption in ("missing", "extra", "shape", "dtype"):
            with self.subTest(corruption=corruption):
                header = copy.deepcopy(self.header)
                if corruption == "missing":
                    del header[key]
                elif corruption == "extra":
                    header[key.replace("k_proj", "v_proj")] = header[key]
                elif corruption == "shape":
                    header[key]["shape"] = [2048, 3840]
                else:
                    header[key]["dtype"] = "I8"
                self.assertNotEqual(self.run_probe(self.config, header).returncode, 0)


if __name__ == "__main__":
    unittest.main()
