"""Compare native generation with saved Transformers greedy token IDs."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", required=True, help="Accelerator device type")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from infinilm import _core as core
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import GenerationConfig, InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    cases = json.loads(args.reference.read_text(encoding="utf-8"))
    max_length = max(
        len(case["input_ids"]) + len(case["generated_ids"]) for case in cases
    )
    engine = InferEngine(
        args.model,
        device=core.device(args.device, 0),
        cache_config=StaticKVCacheConfig(1, max_length),
    )
    load_model_state_dict_by_file(engine, args.model, dtype=core.bfloat16)

    results = []
    for case in cases:
        ids = core.from_list([case["input_ids"]], dtype=core.int64)
        expected = case["generated_ids"]
        output = engine.generate(
            ids,
            GenerationConfig(
                max_new_tokens=len(expected),
                temperature=0.0,
                top_k=1,
                top_p=1.0,
            ),
        )
        actual = [int(token.to_numpy().item()) for token in output]
        record = {**case, "actual_ids": actual, "match": actual == expected}
        print(json.dumps(record, ensure_ascii=False), flush=True)
        results.append(record)

    args.output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    matches = sum(result["match"] for result in results)
    print(f"Exact greedy token matches: {matches}/{len(results)}", flush=True)
    if matches != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
