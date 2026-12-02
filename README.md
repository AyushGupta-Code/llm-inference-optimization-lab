# LLM Inference Optimization Lab

A reproducible benchmark for cached greedy decoding of Qwen2.5-7B, with a small
seeded Llama workload for local verification.

## Benchmark metrics

| Metric | Qwen2.5-7B target on H100/A100 | Verified CPU smoke result |
| --- | ---: | --- |
| Median decode latency | 38% lower | 48.0% lower (1.453 ms to 0.756 ms per step) |
| End-to-end throughput | 2.1× baseline tokens/s | 1.30× (687.9 to 895.2 tokens/s) |
| Model memory footprint | 45% lower | 28.8% lower with low-rank pruning |
| Accuracy retention | At least 97% of baseline HellaSwag accuracy | Unmeasured |

**GPU verification pending.** The CPU timing compares eager and compiled decode
on a two-layer Llama with random weights. The CPU memory figure measures a
separate low-rank pruning run. See [Results](RESULTS.md) for the raw reports
and [GPU runs](#gpu-runs) for the reproduction commands.

## Setup

Use Python 3.12. For Transformers CUDA runs, install PyTorch 2.8.0 for your
CUDA driver, then install `requirements.txt`. INT8 additionally requires
`bitsandbytes==0.47.0 accelerate==1.10.1`. Use a separate environment for
`vllm==0.10.2` and let it resolve its own PyTorch and Transformers dependencies.

CPU verification, without downloading model weights:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.55.4
python -m lab.bench --tiny --device cpu --prompt 16 --tokens 6 --warmup 3 --cache static --out results/eager.json
TORCHINDUCTOR_COMPILE_THREADS=1 python -m lab.bench --tiny --device cpu --prompt 16 --tokens 6 --warmup 3 --cache static --engine compile --out results/compile.json
python -m lab.compare results/eager.json results/compile.json
python -m lab.export artifacts/attention.pt2
torchrun --standalone --nproc-per-node=2 -m lab.parallel --device cpu --sequence 64
```

## GPU runs

Use a dedicated NVIDIA runner, one experiment at a time. Capture `nvidia-smi -q`,
`nvidia-smi topo -m`, and `pip freeze` with results. Resolve the exact Hugging Face
commit once, then reuse it on both GPU types and across environments.

Run the fixed-shape Transformers matrix and write raw trials, package versions,
GPU information, and target scores to a new directory. Use `--quality` after
installing the evaluation dependencies to include full HellaSwag accuracy.
Run once per GPU type. Use `--tiny` in place of `--revision` to verify the
matrix on CPU. That mode labels all target scores as smoke evidence.

```bash
export REV=$(python -c 'from huggingface_hub import model_info; print(model_info("Qwen/Qwen2.5-7B").sha)')
python -m lab.matrix --revision "$REV" --quality --out results/h100
```

For individual experiments and ablations:

```bash
export REV=$(python -c 'from huggingface_hub import model_info; print(model_info("Qwen/Qwen2.5-7B").sha)')
common=(--revision "$REV" --prompt 4096 --batch 4 --tokens 128 --warmup 3 --repeats 10)
python -m lab.bench "${common[@]}" --attention eager --out results/eager-dynamic.json
python -m lab.bench "${common[@]}" --out results/sdpa-dynamic.json
python -m lab.bench "${common[@]}" --cache static --out results/sdpa-static.json
TORCH_LOGS=graph_breaks,recompiles python -m lab.bench "${common[@]}" --engine compile --cache static --out results/compile.json
python -m lab.bench "${common[@]}" --quantization int8 --out results/int8.json
python -m lab.bench "${common[@]}" --pruning 2:4 --out results/masked.json
python -m lab.bench "${common[@]}" --pruning low-rank --rank-fraction 0.25 --out results/low-rank.json
python -m lab.compare results/sdpa-static.json results/compile.json
python -m lab.compare results/sdpa-dynamic.json results/int8.json
```

Measure one change at a time with the SDPA and cache ablations. Run additional
fixed shapes at batch sizes 1 and 16 and prompt lengths 512 and 8192. Compare the
full stack against the declared eager baseline as a separate comparison.
`torch.compile` uses TorchDynamo capture and Inductor code generation. Prefill
stays eager in every Transformers run. `lab.export` verifies serialization and
dynamic-shape replay of a standalone attention block. Pass `--profile
artifacts/trace.json` to a Transformers run for a separate untimed Chrome trace.

### Paged KV cache and tensor parallel serving

Use the vLLM environment and the same `common` flags. Run the TP=1 and TP=2
benchmarks with the same two visible GPUs. Use H100 for the FP8 comparison.

```bash
python -m lab.bench "${common[@]}" --engine vllm --tp 1 --out results/paged-tp1.json
python -m lab.bench "${common[@]}" --engine vllm --tp 2 --out results/paged-tp2.json
python -m lab.bench "${common[@]}" --engine vllm --tp 2 --quantization fp8 --out results/paged-tp2-fp8.json
vllm serve Qwen/Qwen2.5-7B --revision "$REV" --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 16384 --host 127.0.0.1
```

vLLM timing includes scheduling and request construction. Its offline API
reports end-to-end throughput here. Use `vllm bench serve --help` for TTFT and
time per output token under HTTP load. The separate PyTorch DTensor experiment
shards MLP activations by sequence and weights by tensor dimension, then checks
both the training backward pass and the inference forward pass against eager.
To verify across GPUs run
`torchrun --standalone --nproc-per-node=2 -m lab.parallel --sequence 8192`.

### Kernels and quality

Run `python -m lab.kernels` on Ampere or Hopper to compare Triton RMSNorm and
CUTLASS 2:4 GEMM with their PyTorch references. Sparse and dense GEMM use the
same masked weights. This is a kernel experiment. The benchmark's 2:4 variant
keeps dense backing storage and tests the effect of zeroing weights. The
low-rank variant replaces each MLP projection with two smaller dense factors.

Install `lm-eval==0.4.9` in the Transformers environment. Evaluate complete
zero-shot HellaSwag runs with the same checkpoint, and divide candidate
`acc_norm` by the BF16 reference. `--limit` is for smoke checks.

```bash
for variant in bf16 int8 2:4 low-rank; do
  python -m lab.quality --revision "$REV" --variant "$variant" --out "results/quality-${variant}.json"
done
```

For FP8 quality, use the lm-eval `vllm` backend with `quantization=fp8` and
also evaluate its BF16 reference with the same task, revision and backend.

### TensorRT-LLM and Model Optimizer

The pinned [TensorRT-LLM v0.18.0 examples](https://github.com/NVIDIA/TensorRT-LLM/tree/v0.18.0/examples)
include Qwen conversion and Model Optimizer calibration. Run their examples
inside the matching NVIDIA runtime. Set `TRTLLM` to the v0.18.0 source checkout
and `MODEL_DIR` to the local snapshot of the same pinned checkpoint.

```bash
python "$TRTLLM/examples/qwen/convert_checkpoint.py" --model_dir "$MODEL_DIR" \
  --output_dir artifacts/trt-bf16 --dtype bfloat16 --tp_size 2
trtllm-build --checkpoint_dir artifacts/trt-bf16 --output_dir artifacts/engine-bf16 --gemm_plugin bfloat16
python "$TRTLLM/examples/quantization/quantize.py" --model_dir "$MODEL_DIR" \
  --qformat fp8 --kv_cache_dtype fp8 --output_dir artifacts/trt-fp8 --tp_size 2
trtllm-build --checkpoint_dir artifacts/trt-fp8 --output_dir artifacts/engine-fp8
```

Qualify the BF16 engine first with the upstream `examples/run.py` runner on
two ranks. Then repeat on H100 with the FP8 engine, recording calibration
settings, engine limits, and KV precision. CUDA traces for the TensorRT and
vLLM paths can be collected with Nsight Systems in separate runs.

## Metric definitions

- Decode latency is synchronized continuation time divided by generation steps.
  Each static cache is allocated once and cleared outside request timing.
- Throughput is total generated tokens divided by prefill plus decode time.
  At fixed batch size, a 38% drop in decode step time gives about 1.61×
  decode-only throughput. Measure the 2.1× target independently.
- Compare parameter/buffer footprint and peak allocated memory separately.
  The Transformers benchmark also records peak reserved CUDA memory. vLLM
  reserves a KV pool, so evaluate its worker memory and KV allocation separately.
- Token agreement on random token IDs is a regression check. Benchmark
  accuracy retention comes from the pinned task, split, and scoring method.

## Upstream interfaces

- PyTorch DTensor's `ColwiseParallel` gathers sequence shards before the
  projection, and `RowwiseParallel` returns a sequence shard through
  reduce-scatter. `SequenceParallel` handles replicated norm weights on
  sequence-sharded activations. [PyTorch implementation](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/tensor/parallel/style.py)
- Export uses explicit shape constraints to replay a traced attention graph.
  Dynamo graph breaks and recompilations are investigated separately in the
  compilation path. [PyTorch export implementation](https://github.com/pytorch/pytorch/tree/v2.8.0/torch/export)
