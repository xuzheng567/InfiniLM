"""Compare native InfiniLM text generation to retained vendor vLLM token IDs."""

import argparse
import hashlib
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    import infinilm.infer_engine as engine

    # This revision reads dtype from HF config rather than LLM(dtype=...).
    # Match the reference FP16 execution without modifying checkpoint files.
    read_config = engine.read_hf_config

    def fp16_config(path):
        config = read_config(path)
        config["dtype"] = config["torch_dtype"] = "float16"
        if "text_config" in config:
            config["text_config"]["dtype"] = "float16"
            config["text_config"]["torch_dtype"] = "float16"
        return config

    engine.read_hf_config = fp16_config
    from infinilm import LLM, SamplingParams
    from transformers import AutoTokenizer

    reference = json.loads(args.reference.read_text())
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    print("START_ENGINE", flush=True)
    start = time.monotonic()
    llm = LLM(
        str(args.model),
        device="metax",
        dtype="float16",
        cache_type="paged",
        num_blocks=16,
        block_size=256,
        max_batch_size=1,
        max_cache_len=4096,
        max_tokens=8,
        attn_backend="paged-attn",
        enable_graph=False,
        enable_prefix_caching=False,
        weight_load_mode="sync",
    )
    result = {
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "dtype": "float16",
        "cache": "paged",
        "tp": 1,
        "graph": False,
        "model_initialization_seconds": time.monotonic() - start,
        "cases": [],
    }
    print("MODEL_READY", flush=True)
    try:
        for round_index in range(args.rounds):
            for case in reference["runs"][0]["entries"]:
                prompt = tokenizer.decode(
                    case["prompt_token_ids"], skip_special_tokens=False
                )
                start = time.monotonic()
                output = llm.generate(
                    prompts=[prompt],
                    use_tqdm=False,
                    sampling_params=SamplingParams(
                        temperature=0, top_k=1, top_p=1, max_tokens=8
                    ),
                )[0]
                actual = list(output.outputs[0].token_ids)
                row = {
                    "round": round_index,
                    "expected": case["token_ids"],
                    "actual": actual,
                    "prompt_tokens": len(case["prompt_token_ids"]),
                    "prompt_match": list(output.prompt_token_ids)
                    == case["prompt_token_ids"],
                    "seconds": time.monotonic() - start,
                }
                row["match"] = row["prompt_match"] and actual == row["expected"]
                result["cases"].append(row)
                args.output.write_text(json.dumps(result, indent=2))
                print("CASE", json.dumps(row), flush=True)
    finally:
        llm.close()
    print("ENGINE_CLOSED", flush=True)
    result["correct"] = bool(result["cases"]) and all(
        row["match"] for row in result["cases"]
    )
    args.output.write_text(json.dumps(result, indent=2))
    if not result["correct"]:
        raise AssertionError("InfiniLM / vLLM token parity failed")
    print("PARITY_PASS", flush=True)


if __name__ == "__main__":
    main()
