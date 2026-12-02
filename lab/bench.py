"""Fixed-token greedy decode benchmarks with separate prefill and decode timing."""

import argparse
import json
import statistics
import time
from pathlib import Path


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B")
    parser.add_argument("--revision")
    parser.add_argument("--engine", choices=["eager", "compile", "vllm"], default="eager")
    parser.add_argument("--attention", choices=["eager", "sdpa"], default="sdpa")
    parser.add_argument("--cache", choices=["dynamic", "static"], default="dynamic")
    parser.add_argument("--quantization", choices=["none", "int8", "fp8"], default="none")
    parser.add_argument("--pruning", choices=["none", "2:4", "low-rank"], default="none")
    parser.add_argument("--rank-fraction", type=float, default=0.25)
    parser.add_argument("--profile", type=Path, help="Write an untimed PyTorch Chrome trace")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--prompt", type=int, default=512)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tiny", action="store_true", help="Use a seeded local random Llama")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.tp, args.prompt, args.batch, args.repeats) < 1 or args.tokens < 2 or args.warmup < 0:
        parser.error("Positive shapes and repeats, at least two generated tokens, and nonnegative warmup required")
    if args.engine == "compile" and args.cache != "static":
        parser.error("Compile requires --cache static")
    if not 0 < args.rank_fraction <= 1:
        parser.error("Rank fraction must be in (0, 1]")
    if args.pruning != "none" and (args.engine == "vllm" or args.quantization != "none"):
        parser.error("In-process pruning requires an unquantized Transformers model")
    if args.engine == "vllm" and args.profile:
        parser.error("PyTorch trace capture is available for Transformers engines")
    if args.engine == "vllm":
        if args.device != "cuda" or args.tiny or args.cache != "dynamic" or args.quantization == "int8":
            parser.error("vLLM requires CUDA and uses its own paged cache; supported quantization is FP8")
    elif args.tp != 1 or args.quantization == "fp8":
        parser.error("Use vLLM for tensor parallelism and FP8")
    if args.tiny and args.quantization != "none":
        parser.error("Quantization requires a pretrained checkpoint")
    if args.device == "cpu" and args.quantization != "none":
        parser.error("Quantization requires CUDA")
    return args


def hf_runner(args, torch, dtype):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, DynamicCache
    from transformers import LlamaConfig, LlamaForCausalLM, StaticCache

    torch.manual_seed(args.seed)
    if args.tiny:
        config = LlamaConfig(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        )
        config._attn_implementation = args.attention
        model = LlamaForCausalLM(config).to(device=args.device, dtype=dtype)
    else:
        kwargs = dict(revision=args.revision, torch_dtype=dtype, attn_implementation=args.attention)
        if args.quantization == "int8":
            kwargs.update(quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map={"": 0})
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
        if args.quantization == "none":
            model.to(args.device)
    if args.pruning != "none":
        from lab.prune import prune_mlp

        with torch.no_grad():
            prune_mlp(model, args.pruning, args.rank_fraction)
    model.eval()
    forward = model.forward
    decode = torch.compile(forward, dynamic=False) if args.engine == "compile" else forward
    vocab = model.config.vocab_size
    prompts = prompt_ids(args, torch, vocab).to(args.device)
    positions = torch.arange(args.prompt + args.tokens, device=args.device)

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()

    static_cache = None
    if args.cache == "static":
        static_cache = StaticCache(config=model.config, max_cache_len=args.prompt + args.tokens,
                                   batch_size=args.batch, device=args.device, dtype=dtype)

    @torch.inference_mode()
    def run():
        cache = static_cache
        if cache is None:
            cache = DynamicCache()
        else:
            cache.reset()
        sync()
        start = time.perf_counter()
        logits = forward(input_ids=prompts, past_key_values=cache, use_cache=True,
                         cache_position=positions[:args.prompt], logits_to_keep=1).logits
        token = logits[:, -1].argmax(dim=-1, keepdim=True)
        sync()
        first = time.perf_counter()
        emitted = [token]
        for index in range(args.prompt, args.prompt + args.tokens - 1):
            logits = decode(input_ids=token, past_key_values=cache, use_cache=True,
                            cache_position=positions[index:index + 1], logits_to_keep=1).logits
            token = logits[:, -1].argmax(dim=-1, keepdim=True)
            emitted.append(token)
        sync()
        stop = time.perf_counter()
        return {
            "total_s": stop - start,
            "first_token_s": first - start,
            "decode_s": stop - first,
            "generated_tokens": args.batch * args.tokens,
            "continuation_tokens": args.batch * (args.tokens - 1),
            "token_ids": torch.cat(emitted, dim=1).tolist(),
        }

    return run, {"checkpoint_revision": getattr(model.config, "_commit_hash", None),
                 "model_footprint_bytes": model.get_memory_footprint()}


def prompt_ids(args, torch, vocab):
    generator = torch.Generator().manual_seed(args.seed)
    return torch.randint(0, vocab, (args.batch, args.prompt), generator=generator)


def vllm_runner(args, torch):
    from vllm import LLM, SamplingParams, TokensPrompt

    llm = LLM(
        model=args.model, revision=args.revision, dtype="bfloat16",
        quantization=None if args.quantization == "none" else args.quantization,
        tensor_parallel_size=args.tp, max_model_len=args.prompt + args.tokens,
        max_num_seqs=args.batch, enable_prefix_caching=False, seed=args.seed,
        skip_tokenizer_init=True,
    )
    config = llm.llm_engine.model_config.hf_config
    prompts = [TokensPrompt(prompt_token_ids=row) for row in prompt_ids(args, torch, config.vocab_size).tolist()]
    sampling = SamplingParams(temperature=0, max_tokens=args.tokens, ignore_eos=True, detokenize=False)

    def run():
        start = time.perf_counter()
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        elapsed = time.perf_counter() - start
        tokens = [list(request.outputs[0].token_ids) for request in outputs]
        return {"total_s": elapsed, "generated_tokens": sum(map(len, tokens)), "token_ids": tokens}

    return run, {"checkpoint_revision": getattr(config, "_commit_hash", None)}


def summarize(samples):
    summary = {
        "total_ms": 1000 * statistics.median(row["total_s"] for row in samples),
        "tokens_per_s": statistics.median(row["generated_tokens"] / row["total_s"] for row in samples),
    }
    if "decode_s" in samples[0]:
        summary.update(
            first_token_ms=1000 * statistics.median(row["first_token_s"] for row in samples),
            decode_ms_per_step=1000 * statistics.median(
                row["decode_s"] / (len(row["token_ids"][0]) - 1) for row in samples
            ),
            decode_tokens_per_s=statistics.median(
                row["continuation_tokens"] / row["decode_s"] for row in samples
            ),
        )
    return summary


def main():
    from importlib.metadata import PackageNotFoundError, version

    import torch

    args = arguments()
    if args.device == "cuda" and torch.cuda.device_count() < args.tp:
        raise SystemExit(f"Need {args.tp} visible CUDA device(s)")
    if args.device == "cpu":
        torch.set_num_threads(1)
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    run, model_metadata = (
        vllm_runner(args, torch) if args.engine == "vllm" else hf_runner(args, torch, dtype)
    )
    for _ in range(args.warmup):
        run()
    track_memory = args.device == "cuda" and args.engine != "vllm"
    if track_memory:
        torch.cuda.reset_peak_memory_stats()
    samples = [run() for _ in range(args.repeats)]
    versions = {}
    for package in ("torch", "transformers", "vllm", "triton", "bitsandbytes"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    report = {
        "config": {key: value for key, value in vars(args).items() if key not in {"out", "profile"}},
        "runtime": {"packages": versions, "cuda": torch.version.cuda, "dtype": str(dtype),
                    "cpu_threads": torch.get_num_threads(),
                    "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                    if args.device == "cuda" else ["cpu"]},
        "model": model_metadata,
        "memory": {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved()} if track_memory else {},
        "summary": summarize(samples),
        "samples": samples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
    if args.profile:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if args.device == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        args.profile.parent.mkdir(parents=True, exist_ok=True)
        with torch.profiler.profile(activities=activities, record_shapes=True, profile_memory=True) as prof:
            run()
        prof.export_chrome_trace(str(args.profile))


if __name__ == "__main__":
    main()
