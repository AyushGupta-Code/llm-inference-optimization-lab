"""Evaluate HellaSwag accuracy using the same Transformers variants as the benchmark."""

import argparse
import json
from pathlib import Path

import torch


def main():
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--variant", choices=["bf16", "int8", "2:4", "low-rank"], default="bf16")
    parser.add_argument("--rank-fraction", type=float, default=0.25)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.batch < 1 or (args.limit is not None and args.limit < 1) or not 0 < args.rank_fraction <= 1:
        parser.error("Use a positive batch size and limit, and rank fraction in (0, 1]")
    kwargs = {"revision": args.revision, "torch_dtype": torch.bfloat16}
    if args.variant == "int8":
        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map={"": 0})
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if args.variant != "int8":
        model.to("cuda")
    if args.variant in {"2:4", "low-rank"}:
        from lab.prune import prune_mlp

        with torch.no_grad():
            prune_mlp(model, args.variant, args.rank_fraction)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    wrapper = HFLM(pretrained=model.eval(), tokenizer=tokenizer, batch_size=args.batch, device="cuda")
    results = simple_evaluate(
        model=wrapper, tasks=["hellaswag"], num_fewshot=0, limit=args.limit, log_samples=False,
    )
    report = {
        "config": {key: value for key, value in vars(args).items() if key != "out"},
        "results": results["results"],
        "task_versions": results["versions"],
        "sample_counts": results["n-samples"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["results"], indent=2))


if __name__ == "__main__":
    main()
