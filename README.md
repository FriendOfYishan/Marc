# Marc: Preserving Adaptive Updates with Limited Optimizer State

**Kai Hu · Syed Sadaqat Ali Shah · Hua Huang**

[Author preprint](arxiv/Marc-arxiv.pdf) · [LaTeX source](arxiv/Marc-arxiv-source.zip) · [Implementation](marc/) · [Measurements and figures](reproduce/)

Marc retains dense momentum and stores the row and column means of squared prediction errors. For an m × n matrix the recurrent state consists of mn + m + n FP32 values and a step counter. The single-pass CUDA implementation also caches derived statistics. Peak training memory depends on the model, activations, and workspace.

## Install

Use Python 3.10 or later with PyTorch 2.3 or later.

~~~bash
git clone git@github.com:FriendOfYishan/Marc.git
cd Marc
python -m pip install -e .
python examples/quickstart.py
~~~

## Train with Marc

~~~python
import torch
from marc import Marc

model = torch.nn.Linear(32, 8)
optimizer = Marc(model.parameters(), lr=3e-4, weight_decay=0.0)
x, y = torch.randn(16, 32), torch.randn(16, 8)
for step in range(10):
    optimizer.zero_grad(set_to_none=True)
    loss = (model(x) - y).square().mean()
    loss.backward()
    optimizer.step()

print(optimizer.state_bytes(include_cache=False))
~~~

Use FP32 parameters with dense gradients. For mixed precision, use autocast around the forward pass. The default `backend="auto"` uses Triton for supported CUDA inputs when installed and PyTorch otherwise. Select `backend="torch"` for paired ablations. To require fused CUDA execution, install `python -m pip install -e ".[triton]"` on a supported system and select `backend="triton"`.

## Paper results

On Pythia-1B the reported peak allocation was 13.34 GiB for Marc and 17.10 GiB for AdamW, with validation perplexities of 16.447 and 16.441 respectively. The [paper](arxiv/Marc-arxiv.pdf) describes the measurement protocol, 550M benchmark and paired ablations.

Recompute appendix rows and selected figures from the included measurements with

~~~bash
python -m pip install -e ".[experiments]"
python reproduce/make_tables.py
python reproduce/draw_evidence.py
~~~

The [diagnostic observer](reproduce/observer.py) records dense histories for the frozen-gradient study. It adds memory overhead. Training datasets, pretrained weights and GPU job infrastructure are excluded.

## Citation

~~~bibtex
@misc{hu2026marc,
  title = {Marc: Preserving Adaptive Updates with Limited Optimizer State},
  author = {Hu, Kai and Shah, Syed Sadaqat Ali and Huang, Hua},
  year = {2026},
  url = {https://github.com/FriendOfYishan/Marc}
}
~~~

The optimizer code is available under the [MIT license](LICENSE).
