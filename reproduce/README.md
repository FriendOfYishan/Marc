# Reproducing the paper tables and figures

Run `python reproduce/make_tables.py` and `python reproduce/draw_evidence.py` from the repository root after installing the experiments extra. Generated tables and figures are written under `reproduce/`, separately from the archived paper.

The `data/` directory contains summarized observations. The diagnostic study pairs methods by training run, checkpoint and matrix. Each method sees the same next gradients. The paired training study compares validation loss across seeds and schedules on independent trajectories.

`observer.py` provides the CUDA instrumentation for six GPT matrices. Construct `Observer(model, output_dir, config)` with the paper's module names and Marc reference configuration. Call `observer.update(optimizer, step)` after global gradient clipping and before `optimizer.step()`. At a measurement checkpoint, call `observer.measure` after the optimizer step with a held-out token stream, the loss and window functions, and a disjoint start offset. Rebuilding the paper tables from archived measurements requires no GPU training.
