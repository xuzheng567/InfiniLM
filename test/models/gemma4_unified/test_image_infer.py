"""Compare C550 image prefill and greedy decode against Transformers evidence."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from infinilm import LLM, SamplingParams
    from infinilm.multimodal.multimodal import resolve_multimodal_inputs

    assets = json.loads(
        (args.package / "assets/media_manifest.json").read_text(encoding="utf-8")
    )["images"]
    refs = {
        entry["id"]: entry
        for entry in json.loads(args.reference.read_text(encoding="utf-8"))
    }
    llm = LLM(
        model_path=args.model,
        device="metax",
        max_batch_size=1,
        cache_type="static",
        max_cache_len=4096,
        enable_prefix_caching=False,
    )
    results = []
    try:
        for asset in assets:
            reference = refs[asset["id"]]
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": asset["prompt"]},
                        {
                            "type": "image_url",
                            "image_url": {"url": str(args.package / asset["path"])},
                        },
                    ],
                }
            ]
            prompt = llm.engine.apply_chat_template(conversation)
            resolved = resolve_multimodal_inputs(conversation)
            processed = llm.engine.process(prompt, resolved["images"], [], [])
            assert processed["input_ids"][0].tolist() == reference["input_ids"]
            ((_, start, end, pixels, xy),) = processed["media_inputs"]
            assert end - start == reference["patch_count"]
            assert (
                hashlib.sha256(pixels.to_numpy().tobytes()).hexdigest()
                == reference["patch_sha256"]
            )
            assert (
                hashlib.sha256(xy.to_numpy().tobytes()).hexdigest()
                == reference["xy_sha256"]
            )
            expected = reference["generated_ids"]
            output = llm.chat(
                conversation,
                sampling_params=SamplingParams(
                    max_tokens=len(expected),
                    temperature=0.0,
                    top_k=1,
                ),
                use_tqdm=False,
            )[0].outputs[0]
            actual = list(output.token_ids)
            prefix = next(
                (i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                min(len(actual), len(expected)),
            )
            summary = {
                "id": asset["id"],
                "prefix": prefix,
                "exact": actual == expected,
                "expected_ids": expected,
                "actual_ids": actual,
                "output": output.text,
            }
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            results.append(summary)
    finally:
        llm.close()
    args.output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not all(row["exact"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
