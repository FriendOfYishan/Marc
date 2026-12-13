# Marc for PyTorch

[Install and run](../README.md) · [Algorithm and proofs](../arxiv/Marc-arxiv.pdf) · [Quickstart](../examples/quickstart.py)

`from marc import Marc, MarcReference, MarcFused`

- [optimizer.py](optimizer.py) implements parameter groups, checkpoint loading, state measurement and backend selection.
- [reference.py](reference.py) implements the PyTorch update and ablations. The update uses the previous history before committing the new momentum and residual statistics.
- [_triton.py](_triton.py) contains the single-pass and multipass CUDA kernels. The first step computes a startup scale. Cached statistics are reconstructed on resume.
- [extensions.py](extensions.py) contains the host variants for Lion, Adafactor, Adam-mini and Muon. C51 names remain available for older experiment scripts.

## Paired comparisons

Use `MarcReference(model.parameters(), lr=3e-4, **options)` for all arms of a matched comparison. Keep seed, data order, training schedule and clipping policy fixed.

| Arm | Python options |
| --- | --- |
| Marc | `{}` |
| Axes only | `dict(alpha=0.0)` |
| Inverse square, A² | `dict(alpha=0.0, innovation="inv_square")` |
| Direct scale compression | `dict(history_rule="total_scale")` |
| Coordinate gain | `dict(innovation="pointwise")` |
| No innovation clipping | `dict(innovation="unclipped")` |

Defaults are `beta=0.9`, `rho=0.999`, `eps2=1e-16`, `alpha=0.5` and `tau=2.0`. Decoupled weight decay defaults to zero. The constructor defaults to `lr=1e-3`. Pass each experiment's learning rate explicitly.

The first dimension indexes rows. Remaining dimensions are flattened into columns. Scalars and vectors keep dense residuals. `state_bytes(include_cache=False)` counts recurrent tensor storage. `state_bytes()` also counts the derived cache, excluding temporary workspace.
