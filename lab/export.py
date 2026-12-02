"""Export and replay an SDPA/RMSNorm inference graph with dynamic sequence length."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(64)

    def forward(self, x):
        q = self.norm(x).reshape(x.shape[0], x.shape[1], 4, 16).transpose(1, 2)
        out = scaled_dot_product_attention(q, q, q, is_causal=True)
        return out.transpose(1, 2).reshape(x.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    block = Attention().eval()
    example = torch.randn(2, 16, 64)
    sequence = torch.export.Dim("sequence", min=4, max=1024)
    graph = torch.export.export(block, (example,), dynamic_shapes=({1: sequence},))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.export.save(graph, args.out)
    replay = torch.export.load(args.out).module()
    for length in (8, 16, 32):
        value = torch.randn(2, length, 64)
        torch.testing.assert_close(replay(value), block(value))
    print(f"Export replay matched eager at sequence lengths 8, 16, 32: {args.out}")


if __name__ == "__main__":
    main()
