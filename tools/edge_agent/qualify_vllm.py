"""Qualify a local W4 checkpoint on an already installed reference vLLM."""

import argparse
import importlib.metadata
import json
import re
import time
from collections import Counter
from pathlib import Path


def inspect_quant_methods(model):
    """Return selected layer methods from the engine worker."""
    return dict(
        Counter(
            type(module.quant_method).__module__
            + "."
            + type(module.quant_method).__name__
            for module in model.modules()
            if hasattr(module, "quant_method")
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model = Path(args.model)
    config = json.loads((model / "config.json").read_text())
    quant = config["quantization_config"]
    if quant.get("bits") != 4 or quant.get("quant_method") != "gptq":
        raise ValueError("Expected the pinned GPTQ INT4 checkpoint.")
    result = {
        "model": str(model),
        "quantization": quant,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ["vllm", "vllm-metax", "torch", "transformers"]
        },
        "settings": {
            "dtype": "float16",
            "tp": 1,
            "max_model_len": 4096,
            "enforce_eager": True,
            "language_model_only": True,
        },
    }
    start = time.monotonic()
    llm = LLM(
        model=str(model),
        tokenizer=str(model),
        dtype="float16",
        quantization="gptq",
        tensor_parallel_size=1,
        max_model_len=4096,
        max_num_seqs=1,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.60,
        enforce_eager=True,
        language_model_only=True,
        disable_custom_all_reduce=True,
        seed=0,
    )
    result["load_seconds"] = time.monotonic() - start
    result["worker_quant_methods"] = llm.apply_model(inspect_quant_methods)
    if not any(
        "GPTQ" in key for worker in result["worker_quant_methods"] for key in worker
    ):
        raise RuntimeError("No GPTQ layer method was selected.")
    tokenizer = AutoTokenizer.from_pretrained(model)
    tasks = [
        ("Compute 2 + 3. Reply with only the integer.", "5"),
        ("Compute 12 * 7. Reply with only the integer.", "84"),
        (
            "Read this passage. "
            + "The blue bird lives near the river. " * 100
            + "The access code is 7319. What is the access code? Reply only with the code.",
            "7319",
        ),
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": task}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for task, _ in tasks
    ]
    params = SamplingParams(temperature=0, max_tokens=64, seed=0)
    result["runs"] = []
    for repeat in range(2):
        start = time.monotonic()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        entries = []
        for (_, expected), output in zip(tasks, outputs, strict=True):
            generated = output.outputs[0]
            text = generated.text.strip()
            answer = text.split("</think>")[-1].strip()
            numbers = re.findall(r"\d+", answer)
            entries.append(
                {
                    "prompt_token_ids": output.prompt_token_ids,
                    "text": text,
                    "token_ids": list(generated.token_ids),
                    "expected": expected,
                    "passed": numbers == [expected],
                    "finish_reason": generated.finish_reason,
                }
            )
        result["runs"].append({"seconds": time.monotonic() - start, "entries": entries})
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["repeat_tokens_match"] = all(
        first["token_ids"] == second["token_ids"]
        for first, second in zip(
            result["runs"][0]["entries"], result["runs"][1]["entries"], strict=True
        )
    )
    result["passed"] = result["repeat_tokens_match"] and all(
        entry["passed"] for run in result["runs"] for entry in run["entries"]
    )
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        "QUALIFICATION_RESULT",
        json.dumps(
            {
                "passed": result["passed"],
                "repeat_tokens_match": result["repeat_tokens_match"],
                "worker_quant_methods": result["worker_quant_methods"],
            }
        ),
        flush=True,
    )
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
