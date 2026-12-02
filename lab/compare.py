"""Compare compatible benchmark reports without conflating decode and serving metrics."""

import argparse
import json
from pathlib import Path


def compare(base, candidate):
    keys = ("model", "revision", "tiny", "seed", "device", "prompt", "batch", "tokens")
    for key in keys:
        if base["config"][key] != candidate["config"][key]:
            raise ValueError(f"Workload differs on {key}")
    if base["model"]["checkpoint_revision"] != candidate["model"]["checkpoint_revision"]:
        raise ValueError("Resolved checkpoint revisions differ")
    if not base["config"]["tiny"] and not (
        base["config"]["revision"] or base["model"]["checkpoint_revision"]
    ):
        raise ValueError("Use a pinned checkpoint revision for comparisons")
    for field in ("devices", "cuda", "dtype"):
        if base["runtime"][field] != candidate["runtime"][field]:
            raise ValueError(f"Runtime differs on {field}")
    before, after = base["summary"], candidate["summary"]
    result = {"end_to_end_throughput_ratio": after["tokens_per_s"] / before["tokens_per_s"]}
    if "decode_ms_per_step" in before and "decode_ms_per_step" in after:
        result["decode_latency_reduction_pct"] = 100 * (1 - after["decode_ms_per_step"] /
                                                            before["decode_ms_per_step"])
    if "model_footprint_bytes" in base["model"] and "model_footprint_bytes" in candidate["model"]:
        result["model_footprint_reduction_pct"] = 100 * (
            1 - candidate["model"]["model_footprint_bytes"] / base["model"]["model_footprint_bytes"]
        )
    if "peak_allocated_bytes" in base["memory"] and "peak_allocated_bytes" in candidate["memory"]:
        result["peak_allocated_reduction_pct"] = 100 * (
            1 - candidate["memory"]["peak_allocated_bytes"] / base["memory"]["peak_allocated_bytes"]
        )
    baseline_tokens = base["samples"][0]["token_ids"]
    candidate_tokens = candidate["samples"][0]["token_ids"]
    matches = [a == b for left, right in zip(baseline_tokens, candidate_tokens, strict=True)
               for a, b in zip(left, right, strict=True)]
    result["greedy_token_agreement_pct"] = 100 * sum(matches) / len(matches)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        result = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
