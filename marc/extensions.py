"""MARC host variants for the paired stability experiments."""
import math

import torch

from .c51_fused import C51Fused
from .muon_muon import muon_update, zeropower_via_newtonschulz5


EPS = 1e-16
RHO = .999
ALPHA = .5
TAU = 2.


def axes_state(grad, state):
    if grad.ndim >= 2:
        state.update(row=grad.new_zeros(grad.shape[0]), col=grad.new_zeros(grad.shape[1]))
    else:
        state["noise"] = torch.zeros_like(grad)


def axes_history(anchor, state, t, gain_only=False):
    correction = 1 - RHO ** (t - 1)
    signal = anchor.square()
    if anchor.ndim < 2:
        variance = signal + state["noise"] / correction
        gain_sq = ALPHA / (variance.mean() + EPS) + (1-ALPHA) / (variance + EPS)
        return variance, gain_sq
    row = state["row"] / correction
    col = state["col"] / correction
    a, b = signal.mean(1) + row, signal.mean(0) + col
    gain_sq = (ALPHA / (a.mean() + EPS)
               + ((1-ALPHA)/2 / (a + EPS))[:, None]
               + ((1-ALPHA)/2 / (b + EPS))[None, :])
    if gain_only:
        return None, gain_sq
    return signal + row[:, None] * (col / row.mean().clamp_min(1e-30)), gain_sq


def axes_commit(grad, momentum, state, beta):
    error_sq = (grad - momentum).square()
    payment = (1-RHO) * beta
    if grad.ndim >= 2:
        state["row"].mul_(RHO).add_(error_sq.mean(1), alpha=payment)
        state["col"].mul_(RHO).add_(error_sq.mean(0), alpha=payment)
    else:
        state["noise"].mul_(RHO).add_(error_sq, alpha=payment)
    momentum.lerp_(grad, 1-beta)


def startup(grad):
    square = grad.square()
    return grad * (square.maximum(square.mean()) + EPS).rsqrt()


class MarcAxis(torch.optim.Optimizer):
    def __init__(self, groups, lr, host):
        super().__init__(groups, dict(lr=lr, host=host, weight_decay=0.))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lion = group["host"] == "Lion"
            beta = .99 if lion else .9
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.reshape(p.shape[0], -1) if p.ndim >= 2 else p.grad
                state = self.state[p]
                if not state:
                    state.update(m=torch.zeros_like(grad), step=0)
                    axes_state(grad, state)
                m = state["m"]
                t = state["step"] + 1
                if t == 1:
                    update = startup(grad)
                else:
                    anchor = m / (1-beta**(t-1))
                    variance, gain_sq = axes_history(anchor, state, t)
                    h = .1 / (1-.9 * beta**(t-1)) if lion else .1 / (1-beta**t)
                    z = ((grad-anchor) * gain_sq.sqrt() * h).clamp_(-TAU, TAU)
                    update = anchor * (variance + EPS).rsqrt() + z
                    if lion:
                        update = (.9*m + .1*grad).sign_() * update.abs_().clamp_max_(1)
                if not lion:
                    # Match torch.optim.Adafactor's relative step and RMS cap d=1.
                    scale = (p.norm() / math.sqrt(p.numel())).clamp_min_(1e-3)
                    cap = (update.norm() / math.sqrt(p.numel())).clamp_min_(1)
                    update.mul_(scale / cap)
                rate = lr if lion else min(lr, t**-.5)
                p.mul_(1-lr*wd).add_(update.reshape_as(p), alpha=-rate)
                axes_commit(grad, m, state, beta)
                state["step"] = t


def mini_block_width(host, group):
    name, p = group["name"], group["params"][0]
    if any(part in name for part in host.adam_block_names):
        return 1
    if any(part in name for part in host.wqk_names):
        return host.head_numel
    row_names = host.embd_names | host.output_names | host.wv_names | host.mlp_names | host.attn_proj_names
    if any(part in name for part in row_names):
        assert p.ndim == 2
        return p.shape[1]
    return p.numel()


class MarcAdamMini(torch.optim.Optimizer):
    def __init__(self, host, innovation):
        groups = []
        for group in host.param_groups:
            groups.append(dict(group, block_width=mini_block_width(host, group), innovation=innovation))
        super().__init__(groups, {})
        self.qkv_views = getattr(host, 'qkv_views', [])
        self.qkv_rows = getattr(host, 'qkv_rows', {})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            p, = group["params"]
            if p.grad is None:
                continue
            grad = p.grad.reshape(-1, group["block_width"])
            beta, rho = group["beta1"], group["beta2"]
            state = self.state[p]
            if not state:
                state.update(m=torch.zeros_like(grad), noise=grad.new_zeros((grad.shape[0], 1)), step=0)
            m, noise = state["m"], state["noise"]
            t = state["step"] + 1
            if t == 1:
                update = startup(grad)
            else:
                anchor = m / (1-beta**(t-1))
                signal = anchor.square()
                residual = noise / (1-rho**(t-1))
                inverse_scale = (signal + residual + EPS).rsqrt()
                delta = (grad-anchor) * ((1-beta) / (1-beta**t))
                if group["innovation"]:
                    level = signal.mean(1, keepdim=True) + residual
                    gain = (ALPHA / (level.mean() + EPS) + (1-ALPHA) / (level + EPS)).sqrt()
                    update = anchor * inverse_scale + (delta * gain).clamp_(-TAU, TAU)
                else:
                    update = (anchor + delta) * inverse_scale
            noise.mul_(rho).add_((grad-m).square().mean(1, keepdim=True), alpha=beta*(1-rho))
            m.lerp_(grad, 1-beta)
            lr = group["lr"]
            p.mul_(1-lr*group["weight_decay"]).add_(update.reshape_as(p), alpha=-lr)
            state["step"] = t


class MarcMuon(C51Fused):
    def __init__(self, host, clip_hidden):
        super().__init__(host.param_groups, single_pass=True)
        self.clip_hidden = clip_hidden

    @torch.no_grad()
    def step(self):
        groups = self.param_groups
        self.param_groups = [group for group in groups if not group["use_muon"]]
        try:
            super().step()
        finally:
            self.param_groups = groups
        for group in groups:
            if not group["use_muon"]:
                continue
            beta, lr = group["momentum"], group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                    if self.clip_hidden:
                        axes_state(grad, state)
                        state["step"] = 0
                m = state["momentum_buffer"]
                if self.clip_hidden:
                    t = state["step"] + 1
                    h = 1-beta**2
                    direction = grad * h
                    if t > 1:
                        anchor = m / (1-beta**(t-1))
                        _, gain_sq = axes_history(anchor, state, t, gain_only=True)
                        gain = gain_sq.sqrt()
                        # Preserve the host's raw Nesterov direction when clipping is inactive.
                        innovation = ((grad-anchor) * (h*gain)).clamp_(-TAU, TAU) / gain
                        direction = (1-beta**(t+1))*anchor + innovation
                    update = zeropower_via_newtonschulz5(direction, steps=5)
                    update *= max(1, p.shape[0]/p.shape[1])**.5
                    axes_commit(grad, m, state, beta)
                    state["step"] = t
                else:
                    update = muon_update(grad, m, beta=beta)
                p.mul_(1-lr*group["weight_decay"]).add_(update.reshape_as(p), alpha=-lr)
