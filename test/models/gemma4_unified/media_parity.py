"""Compare media prefill and greedy decode against Transformers evidence."""

import argparse
import hashlib
import json
from pathlib import Path


def compare_matched_prefixes(llm, processed, expected, reference_scores, divergence):
    from infinilm import _core as core

    engine = llm.engine.model_runner.model_engine
    ids = processed["input_ids"][0].tolist()
    past = 0
    matches = 0
    errors = []
    disagreements = []
    first_scores = {}
    for step, (token, scores) in enumerate(
        zip(expected, reference_scores, strict=True)
    ):
        tokens = ids if step == 0 else [expected[step - 1]]
        total = past + len(tokens)
        result = engine.forward_raw(
            core.from_list([tokens], dtype=core.int64),
            position_ids=core.from_list([list(range(past, total))], dtype=core.int64),
            past_kv_lengths=core.from_list([past], dtype=core.int32),
            total_kv_lengths=core.from_list([total], dtype=core.int32),
            input_offsets=core.from_list([0, len(tokens)], dtype=core.int32),
            cu_seqlens=core.from_list([0, total], dtype=core.int32),
            sample_all_positions=False,
            media_inputs=processed["media_inputs"] if step == 0 else None,
            temperature=0.0,
            top_k=1,
        )
        past = total
        logits = llm.engine._logits_to_numpy(result["logits"])[0, -1]
        predicted = int(result["output_ids"].to_numpy().item())
        matches += predicted == token
        errors.extend(abs(float(logits[int(i)]) - score) for i, score in scores.items())
        if predicted != token:
            correct, other = str(token), str(predicted)
            disagreements.append(
                {
                    "step": step + 1,
                    "reference_id": token,
                    "infinilm_id": predicted,
                    "reference_margin": scores[correct] - scores[other]
                    if other in scores
                    else None,
                    "infinilm_margin": float(logits[predicted] - logits[token]),
                }
            )
        if divergence is not None and step == divergence[0]:
            chosen = [str(token), str(divergence[1])]
            first_scores = {
                "reference_scores": {i: scores.get(i) for i in chosen},
                "infinilm_scores": {i: float(logits[int(i)]) for i in chosen},
            }
    return {
        **first_scores,
        "matched_prefix_scores": {
            "steps": len(expected),
            "top1_matches": matches,
            "mean_absolute_top8_error": sum(errors) / len(errors),
            "disagreements": disagreements,
        },
    }


def main(modality):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", required=True, help="Accelerator device type")
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from infinilm import LLM, SamplingParams
    from infinilm.multimodal.multimodal import resolve_multimodal_inputs

    assets = json.loads(
        (args.package / "assets/media_manifest.json").read_text(encoding="utf-8")
    )[modality + "s"]
    refs = {
        entry["id"]: entry
        for entry in json.loads(args.reference.read_text(encoding="utf-8"))
    }
    llm = LLM(
        model_path=args.model,
        device=args.device,
        dtype="bfloat16",
        max_batch_size=1,
        cache_type="static",
        max_cache_len=4096,
        enable_prefix_caching=False,
    )
    results = []
    media_type = modality + "_url"
    try:
        for asset in assets:
            reference = refs[asset["id"]]
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": asset["prompt"]},
                        {
                            "type": media_type,
                            media_type: {"url": str(args.package / asset["path"])},
                        },
                    ],
                }
            ]
            prompt = llm.engine.apply_chat_template(conversation)
            resolved = resolve_multimodal_inputs(conversation, accept_audio=True)
            processed = llm.engine.process(
                prompt, resolved["images"], [], resolved["audios"]
            )
            assert processed["input_ids"][0].tolist() == reference["input_ids"]
            ((kind, start, end, values, xy),) = processed["media_inputs"]
            assert kind == modality
            field = "patch" if modality == "image" else "frame"
            assert end - start == reference[f"{field}_count"]
            assert (
                hashlib.sha256(values.to_numpy().tobytes()).hexdigest()
                == reference[f"{field}_sha256"]
            )
            if modality == "image":
                assert (
                    hashlib.sha256(xy.to_numpy().tobytes()).hexdigest()
                    == reference["xy_sha256"]
                )
            else:
                assert xy is None
            expected = reference["generated_ids"]
            output = llm.chat(
                conversation,
                sampling_params=SamplingParams(
                    max_tokens=reference.get("max_new_tokens", 128),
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
                "input_tokens": len(reference["input_ids"]),
                "media_rows": end - start,
                "expected_ids": expected,
                "actual_ids": actual,
                "output": output.text,
            }
            if expected and "top_scores" in reference:
                divergence = (
                    (prefix, actual[prefix])
                    if prefix < min(len(actual), len(expected))
                    else None
                )
                summary.update(
                    compare_matched_prefixes(
                        llm, processed, expected, reference["top_scores"], divergence
                    )
                )
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            results.append(summary)
    finally:
        llm.close()
    args.output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not all(row["exact"] for row in results):
        raise SystemExit(1)
