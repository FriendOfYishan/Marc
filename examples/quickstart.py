"""Minimal quickstart: drop-in replacement of AdamW with Marc."""

import torch
import torch.nn as nn

from marc import Marc, MarcReference


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = nn.Sequential(
        nn.Linear(1024, 2048, bias=False),
        nn.GELU(),
        nn.Linear(2048, 1024, bias=False),
    ).to(device)

    # Single-pass fused Triton kernel on CUDA; pure-PyTorch reference on CPU/fallback
    opt_cls = Marc if device == "cuda" else MarcReference
    optimizer = opt_cls(
        model.parameters(),
        lr=3e-4,
        beta=0.9,
        rho=0.999,
        alpha=0.5,
        tau=2.0,
        weight_decay=0.01,
    )

    for step in range(5):
        x = torch.randn(16, 1024, device=device)
        loss = model(x).pow(2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        print(f"step={step + 1} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
