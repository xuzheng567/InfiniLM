# Compatibility facade: all native types are registered once by the LM module.
import importlib.util
import sys

# Linked Torch providers load libtorch through the native module. Initialize
# Torch's Python extension first when installed so its teardown order is valid.
# Keep native builds usable without the optional Torch package.
if importlib.util.find_spec("torch") is not None:
    importlib.import_module("torch")

from _infinilm import _core as _infinicore  # noqa: E402 - Torch must initialize first.

sys.modules[__name__ + "._infinicore"] = _infinicore

__all__ = ["_infinicore"]
