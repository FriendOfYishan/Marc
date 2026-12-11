# Marc: Compressing Residuals While Preserving Weighted Residual Energy

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.3-ee4c2c.svg)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/Triton-Single--Pass%20Kernel-blue.svg)](https://triton-lang.org/)

Official implementation of **Marc** (**M**arginally **a**dditive **r**esidual **c**orrection), a memory-efficient adaptive optimizer that retains dense first-order momentum, factors only the gradient prediction-error residual into row and column means (`mn + m + n` FP32 state entries per matrix vs. `2mn` for AdamW), and scales a clipped innovation with an **additive squared gain** whose weighted historical residual energy is provably exact from the stored margins.

> **Authors:** Kai Hu (Beijing International Studies University), Syed Sadaqat Ali Shah (Beijing International Studies University), Hua Huang (Chongqing University of Posts and Telecommunications)

---

## Why Marc?

- **~50% Optimizer State (`4.01` vs. `8.00 B/param`)**: Keeps persistent coordinatewise scale in dense momentum $M_t$ and compresses only the residual prediction error $(G_t - M_{t-1})^2$ into row/column means $r_t, c_t$.
- **Faster Than Fused AdamW at Scale**: A single-pass fused Triton kernel accumulates row and column reductions during parameter/momentum writeback, running **$2.18\times$ faster** per optimizer step than PyTorch fused AdamW at 550M (`17.45 ms` vs. `38.06 ms`) and **$2.49\times$ faster** at 1B (`27.16 ms` vs. `67.83 ms`), while cutting peak VRAM by **21.5%–22.0%**.
- **Exact Marginal Energy Budget**: Proves that an additive squared gain $K_{ij}^2 = \frac{\alpha}{v_0+e} + \frac{1-\alpha}{2}\left(\frac{1}{a_i+e} + \frac{1}{b_j+e}\right)$ is the exact condition for weighted historical residual energy to survive row–column compression.
- **Drop-In & Transferable**: Works out-of-the-box with fixed defaults (`beta=0.9, rho=0.999, alpha=0.5, tau=2.0`) across LLMs and Vision Transformers, and transfers cleanly to **Adam-mini**, **Adafactor**, and **Muon**.

---

## Key Results

### 1. Pythia-1B Continued Pretraining (2 Seeds, 41.77M FineWeb-Edu Tokens)

| Method | Val PPL ↓ | Test PPL ↓ | Peak VRAM ↓ | Opt. Step ↓ | State (B/p) | 6-Task Avg ↑ |
|---|---:|---:|---:|---:|---:|---:|
| AdamW (Fused) | 16.441 | 15.968 | 17.10 GiB | 67.7 ms | 8.000 | **58.78%** |
| **Marc (Ours)** | **16.447** | **15.974** | **13.34 GiB (−22%)** | **27.2 ms (2.49×)** | **4.009** | **58.76%** |
| AdamW 8-bit | 16.447 | 15.974 | 11.48 GiB | 54.3 ms | 2.032 | 58.70% |
| Adam-mini | 16.552 | 16.079 | 13.33 GiB | 98.1 ms | 4.003 | 58.78% |
| Lion | 16.750 | 16.260 | 13.33 GiB | 93.5 ms | 4.000 | 58.14% |

![Pythia-1B Results](assets/fig3_pythia1b_tripanel.png)

### 2. 550M GPT Pretraining (1B Tokens) & 8-Task Zero-Shot Downstream Suite

| Method | State (B/p) | Throughput ↑ | Peak VRAM ↓ | Val PPL ↓ | SciQ | BoolQ | PIQA | WinoG. | OBQA | HellaS. | ARC-C | CSQA | **Avg-8 ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Marc (Ours)** | **4.01** | **9,143 tok/s** | **7.69 GiB** | 21.06 | **64.10** | **62.14** | **61.92** | 52.17 | **31.80** | 30.79 | 24.40 | 19.66 | **43.37%** |
| AdamW (Fused) | 8.00 | 8,991 tok/s | 9.80 GiB | 20.74 | 63.90 | 61.35 | 60.99 | **52.57** | 30.60 | 31.45 | 25.43 | **19.82** | 43.26% |
| Muon | 4.16 | 6,617 tok/s | 7.76 GiB | **19.36** | 61.90 | 56.02 | 61.37 | 51.70 | 30.60 | **31.87** | **26.19** | 19.41 | 42.38% |
| Lion | 4.00 | — | — | 67.72 | 42.90 | 59.33 | 52.83 | 50.04 | 24.20 | 26.48 | 22.87 | 19.66 | 37.29% |
| Adam-mini | 4.00 | — | — | 460.61 | 24.10 | 37.80 | 50.76 | 49.17 | 24.00 | 25.85 | 23.72 | 19.33 | 31.84% |

![550M Results](assets/fig4_550m_tripanel.png)

### 3. 225M WSD (3 Seeds), ViT-S/16 Tiny-ImageNet-200 (3 Seeds) & Cross-Optimizer Extensions
- **225M GPT + WSD (3 seeds, 150M tokens)**: Marc (`37.09 ± 0.11` PPL) outperforms AdamW (`37.91 ± 0.28`), Adafactor (`38.31`), AdamW 8-bit (`38.40`), and Adam-mini (`41.40 ± 2.71`).
- **ViT-S/16 Tiny-ImageNet-200 (`224×224`, 150 epochs, 3 seeds)**: Marc-aligned (`52.83 ± 0.84%` Top-1, `76.72 ± 0.82%` Top-5) outperforms both AdamW (`47.96 ± 0.85%`, **+4.87 pp**) and Lion (`47.86 ± 7.21%`, **+4.97 pp**, which suffers mid-training collapse on seeds 33 & 44) at half the optimizer state of AdamW (`4.05` vs. `8.00 B/param`), behind 2D-orthogonalized Muon (`61.96 ± 0.12%`).
- **Cross-Optimizer Transferability**: Integrating Marc's residual compression + clipped innovation improves **Adam-mini** (`-0.12 / -0.35 / -1.18` NLL across `1× / 2× / 4×` LR), **Adafactor** (`-0.20 / -0.21 / -0.31` NLL), and **Muon** (`-16.9%` state & `-0.77 GiB` VRAM on Pythia-1B).

![ViT-S/16 Tiny-ImageNet-200 3-Seed Results](assets/figA2_vit_s16_tiny_imagenet.png)

![Cross-Optimizer Extensions](assets/figA4_extensions_3way.png)

---

## Installation

```bash
git clone https://github.com/FriendOfYishan/Marc.git
cd Marc
pip install -e .
# For the single-pass fused Triton kernel on CUDA GPUs (Linux):
pip install "triton>=3.0"
```

---

## Quickstart

```python
import torch
from marc import Marc, MarcReference

model = YourModel().cuda()

# Single-pass fused Triton implementation (CUDA)
optimizer = Marc(
    model.parameters(),
    lr=3e-4,
    beta=0.9,
    rho=0.999,
    alpha=0.5,
    tau=2.0,
    weight_decay=0.01,
)

# Pure-PyTorch reference implementation (CPU / debugging / exact verification)
# optimizer = MarcReference(model.parameters(), lr=3e-4, weight_decay=0.01)
```

Run the included sanity check:

```bash
python examples/quickstart.py
```

---

## Repository Structure

```text
Marc/
├── marc/
│   ├── __init__.py       # Public API (Marc, MarcReference, extensions)
│   ├── c51_fused.py      # Single-pass fused Triton kernel (production CUDA)
│   ├── c51_slim.py       # Pure-PyTorch reference implementation
│   ├── extensions.py     # Marc-Adam-mini, Marc-Adafactor (MarcAxis), Marc-Muon
│   └── muon_muon.py      # Newton-Schulz helper for Marc-Muon
├── examples/
│   └── quickstart.py     # Minimal runnable PyTorch example
├── assets/               # Paper figures
├── pyproject.toml
└── LICENSE
```

---

## Citation

If you find Marc useful in your research, please cite:

```bibtex
@article{hu2026marc,
  title={Marc: Compressing Residuals While Preserving Weighted Residual Energy},
  author={Hu, Kai and Shah, Syed Sadaqat Ali and Huang, Hua},
  journal={arXiv preprint},
  year={2026}
}
```
