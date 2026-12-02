"""Verify tensor and sequence sharding on a transformer MLP with forward and backward parity."""

import argparse
import os

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel
from torch.distributed.tensor.parallel import SequenceParallel, parallelize_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--sequence", type=int, default=8192)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if args.sequence < world or args.sequence % world:
        parser.error("Sequence length must be a positive multiple of world size")
    device = torch.device("cpu")
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    mesh = init_device_mesh(args.device, (world,))
    try:
        torch.manual_seed(42)
        torch.set_num_threads(1)
        reference = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 512, bias=False),
            nn.SiLU(), nn.Linear(512, 128, bias=False),
        ).to(device)
        import copy
        parallel = parallelize_module(copy.deepcopy(reference), mesh, {
            "0": SequenceParallel(sequence_dim=1, use_local_output=False),
            "1": ColwiseParallel(input_layouts=Shard(1)),
            "3": RowwiseParallel(output_layouts=Shard(1), use_local_output=False),
        })
        inputs = torch.randn(1, args.sequence, 128, device=device)
        shard = inputs.chunk(world, dim=1)[dist.get_rank()].contiguous()
        expected = reference(inputs)
        actual = parallel(shard).full_tensor()
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        expected.square().mean().backward()
        actual.square().mean().backward()
        for baseline, sharded in zip(reference.parameters(), parallel.parameters(), strict=True):
            torch.testing.assert_close(sharded.grad.full_tensor(), baseline.grad, rtol=1e-4, atol=1e-5)
        if dist.get_rank() == 0:
            print(f"Forward and gradient parity verified on {world} {args.device} ranks")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
