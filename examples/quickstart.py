"""After pip install -e . run python examples/quickstart.py from any device."""
import torch
from torch import nn

from marc import Marc


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(64, 16, device=device)
    y = x @ torch.randn(16, 4, device=device)
    model = nn.Linear(16, 4).to(device)
    opt = Marc(model.parameters(), lr=0.03, weight_decay=0.01)
    for step in range(51):
        opt.zero_grad(set_to_none=True)
        loss = (model(x) - y).square().mean()
        loss.backward()
        opt.step()
        if step % 10 == 0:
            print(f"{device}  step {step:2d}  MSE {loss.item():.5f}")
    print(f"Recurrent state: {opt.state_bytes(include_cache=False)} bytes")
    print(f"Persistent state including caches: {opt.state_bytes()} bytes")


if __name__ == "__main__":
    main()
