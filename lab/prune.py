"""Apply 2:4 masks or replace MLP projections with truncated low-rank factors."""

import argparse
from pathlib import Path

import torch
from torch import nn


def prune_mlp(model, method, fraction):
    for layer in model.model.layers:
        for name in ("gate_proj", "up_proj", "down_proj"):
            linear = getattr(layer.mlp, name)
            weight = linear.weight
            if method == "2:4":
                groups = weight.reshape(weight.shape[0], -1, 4)
                indices = groups.abs().topk(2, dim=-1).indices
                groups.copy_(torch.zeros_like(groups).scatter_(-1, indices, groups.gather(-1, indices)))
                continue
            rank = max(1, int(fraction * min(weight.shape)))
            if rank * sum(weight.shape) >= weight.numel():
                raise ValueError("The requested factor rank would not reduce parameter count")
            u, singular, vh = torch.linalg.svd(weight.float(), full_matrices=False)
            options = {"device": weight.device, "dtype": weight.dtype}
            first = nn.Linear(linear.in_features, rank, bias=False, **options)
            second = nn.Linear(rank, linear.out_features, bias=linear.bias is not None, **options)
            first.weight.copy_(vh[:rank])
            second.weight.copy_(u[:, :rank] * singular[:rank])
            if linear.bias is not None:
                second.bias.copy_(linear.bias)
            setattr(layer.mlp, name, nn.Sequential(first, second))


@torch.inference_mode()
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path, help="Output directory for the dense 2:4 checkpoint")
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, revision=args.revision, torch_dtype=torch.bfloat16
    )
    prune_mlp(model, "2:4", 0.5)
    model.save_pretrained(args.output)
    AutoTokenizer.from_pretrained(args.checkpoint, revision=args.revision).save_pretrained(args.output)


if __name__ == "__main__":
    main()
