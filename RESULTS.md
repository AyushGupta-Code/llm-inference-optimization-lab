# Results

## Verified CPU smoke run

The run used PyTorch 2.8.0+cpu, Transformers 4.55.4 and one PyTorch thread on a
shared Intel Xeon Platinum 8573C host. Both variants used a seeded two-layer
random Llama, a static cache, SDPA, batch size 1, 16 input tokens and 6 generated
tokens. Medians are over five trials after three warmups per process.

| Metric | Eager | Compiled decode | Change |
| --- | ---: | ---: | ---: |
| Decode step | 1.453 ms | 0.756 ms | 48.0% lower |
| End-to-end throughput | 687.9 tokens/s | 895.2 tokens/s | 1.30× |
| Decode-only throughput | 688.3 tokens/s | 1,323.6 tokens/s | 1.92× |
| First token | 1.458 ms | 2.786 ms | 91.0% higher |
| Greedy token agreement | | | 100% |

[Raw eager report](evidence/cpu/eager.json) · [Raw compile report](evidence/cpu/compile.json)

- Export and reload matched eager attention at sequence lengths 8, 16 and 32.
- Tensor/sequence parallel MLP outputs and parameter gradients matched eager
  across two CPU ranks with Gloo.
- The low-rank MLP reduced this toy model's parameter/buffer footprint from
  427,296 to 304,416 bytes (28.8%). The dense 2:4 mask kept the same footprint.
- CPU decode trace capture completed.

## GPU reproduction status

The 7B benchmark, 2-GPU serving, GPU kernels, quantized quality evaluation
and TensorRT engine builds require GPU verification. The workspace had no
NVIDIA device. The CPU run uses random weights and random token IDs and its
timings and token agreement cannot establish GPU speedups or task accuracy.
