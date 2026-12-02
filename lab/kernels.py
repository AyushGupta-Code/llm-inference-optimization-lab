"""Check and time Triton RMSNorm and CUTLASS semi-structured GEMM on CUDA."""

import argparse
import json

import torch
import triton
import triton.language as tl
from triton.testing import do_bench
from torch.nn import functional as F
from torch.sparse import SparseSemiStructuredTensor, to_sparse_semi_structured


@triton.jit
def rms_norm(x, weights, out, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    values = tl.load(x + row * width + col, col < width, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(values * values, axis=0) / width + 1e-6)
    weight = tl.load(weights + col, col < width, 0).to(tl.float32)
    tl.store(out + row * width + col, values * scale * weight, col < width)


def keep_two_of_four(weight):
    blocks = weight.reshape(*weight.shape[:-1], -1, 4)
    indices = blocks.abs().topk(2, dim=-1).indices
    return torch.zeros_like(blocks).scatter_(-1, indices, blocks.gather(-1, indices)).reshape_as(weight)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--width", type=int, default=4096)
    args = parser.parse_args()
    if args.rows < 1 or args.width < 64 or args.width > 16384 or args.width % 64:
        parser.error("Use positive rows and a width divisible by 64 between 64 and 16384")
    torch.manual_seed(42)
    kwargs = {"device": "cuda", "dtype": torch.float16}
    x = torch.randn(args.rows, args.width, **kwargs)
    weights = torch.randn(args.width, **kwargs)
    out = torch.empty_like(x)

    def eager_norm():
        return F.rms_norm(x, (args.width,), weights, 1e-6)

    def fused_norm():
        rms_norm[(args.rows,)](x, weights, out, args.width, triton.next_power_of_2(args.width))
        return out

    dense = keep_two_of_four(torch.randn(args.width, args.width, **kwargs))
    SparseSemiStructuredTensor._FORCE_CUTLASS = True
    packed = to_sparse_semi_structured(dense)

    def dense_linear():
        return F.linear(x, dense)

    def sparse_linear():
        return F.linear(x, packed)

    torch.testing.assert_close(fused_norm(), eager_norm(), rtol=3e-3, atol=3e-3)
    torch.testing.assert_close(sparse_linear(), dense_linear(), rtol=3e-3, atol=3e-2)
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(),
        "rows": args.rows, "width": args.width,
        "median_ms": {call.__name__: do_bench(call, quantiles=[0.5])[0]
                      for call in (eager_norm, fused_norm, dense_linear, sparse_linear)},
    }, indent=2))


if __name__ == "__main__":
    main()
