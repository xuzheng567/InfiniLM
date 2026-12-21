# Some linked provider stacks load libtorch_python through the native library.
# Initialize its Python module first to keep finalization order deterministic.
# Leave Torch-free native deployments unchanged unless explicitly requested.
import os as _os

if _os.environ.get("INFINILM_PRELOAD_TORCH") == "1":
    import importlib as _importlib

    _importlib.import_module("torch")

from . import _core as _core
from . import base_config, cache, distributed, llm
from .llm import (
    LLM,
    AsyncLLMEngine,
    RequestOutput,
    SamplingParams,
    TokenOutput,
)

__all__ = [
    "distributed",
    "cache",
    "llm",
    "base_config",
    # LLM classes
    "LLM",
    "AsyncLLMEngine",
    "SamplingParams",
    "RequestOutput",
    "TokenOutput",
]
