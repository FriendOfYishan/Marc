"""Direct PyTorch implementation of Algorithm 1 and the matched ablations."""

import torch


def guided_residual(signal, row_signal, col_signal, row, col):
    # Spend at most one copy of B^2, subject to every observed residual margin.
    def room(margin, signal_margin):
        return torch.where(signal_margin > 0, margin / signal_margin.clamp_min(1e-30),
                           torch.inf).amin()

    share = torch.minimum(room(row, row_signal), room(col, col_signal)).clamp(0., 1.)
    row_left = (row - share*row_signal).clamp_min(0.)
    col_left = (col - share*col_signal).clamp_min(0.)
    remainder = row_left[:, None]*col_left[None, :] / row_left.mean().clamp_min(1e-30)
    return share*signal + remainder


def matrix_history_variance(signal, row_signal, col_signal, noise, beta, rho, history_rule):
    if history_rule in ('current', 'guided_residual'):
        return signal + noise
    if history_rule != 'axis_clock':
        raise ValueError(f'Unknown Marc history rule: {history_rule}')
    # Pool the fast squared momentum as a proxy for its unavailable slow EMA.
    # The coordinate floor keeps the historical direction in [-1, 1].
    fraction = min(1., (1-rho)/(1-beta))
    pooled = (row_signal[:, None] + col_signal[None, :]) * .5
    return torch.maximum(signal, noise + fraction*signal + (1-fraction)*pooled)


def update(weight, grad, st, group, measure_protection=False, measure_innovation=False):
    """Apply one update using only the previous history, then commit the EMAs."""
    lr, wd, beta, rho, eps, alpha, tau = (
        group[key] for key in ('lr', 'weight_decay', 'beta', 'rho', 'eps2', 'alpha', 'tau')
    )
    protected, coordinates, clipped, innovations = 0, 0, 0, 0
    matrix = weight.ndim >= 2
    g = grad.reshape(st["r"].numel(), -1) if matrix else grad
    m = st['m'].view_as(g)
    t = st['t'] + 1
    if t == 1:
        square = g.square()
        update = g * (square.maximum(square.mean()) + eps).rsqrt()
    else:
        history = m / (1 - beta**(t-1))
        correction = 1 - rho**(t-1)
        if matrix:
            row, col = st['r'] / correction, st['c'] / correction
            signal = history.square()
            row_signal, col_signal = signal.mean(1), signal.mean(0)
            vr = row_signal + row
            vc = col_signal + col
            if group['history_rule'] == 'guided_residual':
                noise = guided_residual(signal, row_signal, col_signal, row, col)
            else:
                noise = row[:, None] * col[None, :] / row.mean().clamp_min(1e-30)
            if group['history_rule'] == 'total_scale':
                compressed = vr[:, None] * (vc/vr.mean().clamp_min(1e-30))[None, :]
                variance = signal.maximum(compressed)
                if measure_protection:
                    protected = protected + (signal > compressed).sum()
                    coordinates += signal.numel()
            else:
                variance = matrix_history_variance(
                    signal, row_signal, col_signal, noise, beta, rho, group['history_rule']
                )
            if group['innovation'] == 'inv_square':
                u_inv = (vr + eps).reciprocal()
                v_inv = (vc + eps).reciprocal()
                row_a2 = (u_inv / u_inv.mean().clamp_min(1e-30)) * u_inv
                col_a2 = (v_inv / v_inv.mean().clamp_min(1e-30)) * v_inv
                gain_sq = 0.5 * (row_a2[:, None] + col_a2[None, :])
            else:
                local_share = (1-alpha) / 2
                row_gain = alpha / (vr.mean()+eps) + local_share / (vr+eps)
                gain_sq = row_gain[:, None] + (local_share / (vc+eps))[None, :]
        else:
            variance = history.square() + st['n'] / correction
            gain_sq = alpha / (variance.mean()+eps) + (1-alpha) / (variance+eps)
        if group['innovation'] == 'pointwise':
            gain_sq = (variance+eps).reciprocal()
        omega = (1-beta) / (1-beta**t)
        innovation = (g-history) * (omega * gain_sq.sqrt())
        if measure_innovation:
            clipped = clipped + (innovation.abs() > tau).sum()
            innovations += innovation.numel()
        correction_step = innovation if group['innovation'] == 'unclipped' else innovation.clamp(-tau, tau)
        update = history * (variance+eps).rsqrt() + correction_step
    error_sq = (g-m).square()
    m.mul_(beta).add_(g, alpha=1-beta)
    payment = beta * (1-rho)
    if matrix:
        st['r'].mul_(rho).add_(error_sq.mean(1), alpha=payment)
        st['c'].mul_(rho).add_(error_sq.mean(0), alpha=payment)
    else:
        st['n'].mul_(rho).add_(error_sq, alpha=payment)
    weight.mul_(1-lr*wd).add_(update.reshape_as(weight), alpha=-lr)
    return protected, coordinates, clipped, innovations
