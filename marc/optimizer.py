"""Marc optimizers. Importing this module only requires PyTorch."""

import math

import torch

from . import reference


def _validate(group):
    for key in ("lr", "weight_decay", "eps2", "beta", "rho", "alpha", "tau"):
        if not math.isfinite(group[key]):
            raise ValueError(f"{key} must be finite")
    if group["lr"] < 0 or group["weight_decay"] < 0:
        raise ValueError("lr and weight_decay must be nonnegative")
    if not (0 <= group["beta"] < 1 and 0 <= group["rho"] < 1):
        raise ValueError("beta and rho must be in [0, 1)")
    if not 0 <= group["alpha"] <= 1 or group["tau"] <= 0 or group["eps2"] <= 0:
        raise ValueError("alpha must be in [0, 1], tau and eps2 must be positive")
    if group["history_rule"] not in ("current", "total_scale", "axis_clock", "guided_residual"):
        raise ValueError(f"Unknown history_rule: {group['history_rule']}")
    if group["innovation"] not in ("default", "inv_square", "pointwise", "unclipped"):
        raise ValueError(f"Unknown innovation: {group['innovation']}")
    if group["innovation"] == "inv_square" and group["alpha"] != 0:
        raise ValueError("The A² ablation requires alpha=0")


class Marc(torch.optim.Optimizer):
    """Marginally additive residual correction (Algorithm 1).

    Parameters must be FP32 with dense gradients. The first dimension indexes
    rows and all trailing dimensions form the columns. Scalars and vectors keep
    a full residual. Use autocast with FP32 master weights for mixed precision.

    backend="auto" uses single-pass Triton for eligible CUDA tensors and
    PyTorch otherwise. "torch" forces the reference and "triton" is strict.
    eps2 is added to the squared scale. Weight decay is decoupled.
    """

    def __init__(
        self, params, lr=1e-3, beta=0.9, rho=0.999, eps2=1e-16,
        weight_decay=0.0, alpha=0.5, tau=2.0, *, backend="auto",
        single_pass=True, history_rule="current", innovation="default", wd=None,
    ):
        if backend not in ("auto", "torch", "triton"):
            raise ValueError("backend must be 'auto', 'torch' or 'triton'")
        if wd is not None:
            if weight_decay != 0 and weight_decay != wd:
                raise ValueError("Specify only one of weight_decay and its legacy alias wd")
            weight_decay = wd
        defaults = dict(lr=lr, beta=beta, rho=rho, eps2=eps2,
                        weight_decay=weight_decay, alpha=alpha, tau=tau,
                        history_rule=history_rule, innovation=innovation)
        _validate(defaults)
        self.backend = backend
        self.single_pass = single_pass
        self._kernels = None
        super().__init__(params, defaults)

    def add_param_group(self, param_group):
        group = dict(param_group)
        if "wd" in group:
            if "weight_decay" in group:
                raise ValueError("Specify only one weight decay per group")
            group["weight_decay"] = group.pop("wd")
        _validate({**self.defaults, **group})
        super().add_param_group(group)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # Older releases did not serialize the reference options. All fused
        # statistics and reduction buffers can be rebuilt from m/r/c.
        self._kernels = None
        for group in self.param_groups:
            for key in ("alpha", "tau", "history_rule", "innovation"):
                group.setdefault(key, self.defaults[key])
            _validate(group)

    @property
    def _scratch(self):
        return {} if self._kernels is None else self._kernels._scratch

    @property
    def _next_meta(self):
        return {} if self._kernels is None else self._kernels._next_meta

    def state_bytes(self, *, include_cache=True):
        """Persistent tensor payload, excluding temporary workspace and Python objects."""
        tensors = (v for state in self.state.values() for v in state.values()
                   if isinstance(v, torch.Tensor))
        size = sum(v.numel() * v.element_size() for v in tensors)
        if include_cache:
            size += sum(v.numel() * v.element_size() for v in self._next_meta.values())
        return size

    def _rows(self, p):
        return p.shape[0]

    def _select_backend(self, p, grad, group, h, diagnostics):
        if self.backend == "torch":
            return None
        guided = group["history_rule"] == "guided_residual"
        eligible = (
            p.is_cuda and p.is_contiguous() and grad.is_contiguous()
            and max(h, p.numel() // h) <= 65536 and p.numel() <= 2**31 - 1
            and (group["history_rule"] == "current" or (guided and self.single_pass))
            and group["innovation"] == "default" and not diagnostics
        )
        if not eligible:
            if self.backend == "triton":
                raise ValueError("Triton needs contiguous CUDA FP32 tensors, axes <= 65536, "
                                 "32-bit indexing and a supported rule. Use backend='torch' "
                                 "for ablations and diagnostics.")
            return None
        if self._kernels is None:
            try:
                from ._triton import TritonBackend
            except ModuleNotFoundError as exc:
                if exc.name != "triton":
                    raise
                if self.backend == "triton":
                    raise ImportError("Install the 'triton' extra for the fused backend") from exc
                return None
            self._kernels = TritonBackend(self.single_pass, guided)
        if self._kernels.guided != guided:
            if self.backend == "triton":
                raise ValueError("All fused groups must use the same history_rule")
            return None
        return self._kernels

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        measure_floor = getattr(self, "measure_protection", False)
        measure_clip = getattr(self, "measure_innovation", False)
        protected = coordinates = clipped = innovations = 0
        for group in self.param_groups:
            _validate(group)
            for p in group["params"]:
                grad = p.grad
                if grad is None or not p.numel():
                    continue
                if p.dtype != torch.float32 or grad.layout != torch.strided:
                    raise ValueError("Marc requires FP32 parameters and dense gradients")
                state = self.state[p]
                h = 1 if p.ndim < 2 else self._rows(p)
                if state and p.ndim >= 2:
                    # A legacy fused [1, H, W] checkpoint used H rows.
                    h = state["r"].numel()
                    if h * state["c"].numel() != p.numel():
                        raise ValueError("Marc state dimensions do not match the parameter")
                kernels = self._select_backend(p, grad, group, h, measure_floor or measure_clip)
                if not state:
                    state.update(m=torch.zeros_like(p, memory_format=torch.contiguous_format), t=0)
                    if p.ndim >= 2:
                        state.update(r=p.new_zeros(h), c=p.new_zeros(p.numel() // h))
                    else:
                        state["n"] = torch.zeros_like(p)
                if kernels is None:
                    if self._kernels is not None:
                        self._next_meta.pop(p, None)
                    counts = reference.update(p, grad, state, group, measure_floor, measure_clip)
                    if measure_floor:
                        protected += counts[0]
                        coordinates += counts[1]
                    if measure_clip:
                        clipped += counts[2]
                        innovations += counts[3]
                else:
                    kernels.update(p, grad, state, group)
                state["t"] += 1
        if measure_floor:
            self.last_protection = protected, coordinates
        if measure_clip:
            self.last_innovation = clipped, innovations
        return loss


class MarcReference(Marc):
    """PyTorch implementation, including all paired study controls."""

    def __init__(self, params, lr=1e-3, beta=.9, rho=.999, eps2=1e-16,
                 weight_decay=0., alpha=.5, tau=2., history_rule="current",
                 innovation="default", *, wd=None):
        super().__init__(params, lr, beta, rho, eps2, weight_decay, alpha, tau,
                         backend="torch", history_rule=history_rule,
                         innovation=innovation, wd=wd)


class MarcFused(Marc):
    """Strict CUDA/Triton implementation. Single pass is the paper default."""

    def __init__(self, params, lr=1e-3, beta=.9, rho=.999, eps2=1e-16,
                 weight_decay=0., alpha=.5, tau=2., single_pass=True, guided=False, *, wd=None):
        if guided and not single_pass:
            raise ValueError("Guided reconstruction requires single_pass=True")
        super().__init__(params, lr, beta, rho, eps2, weight_decay, alpha, tau,
                         backend="triton", single_pass=single_pass, wd=wd,
                         history_rule="guided_residual" if guided else "current")
        self.guided = guided
