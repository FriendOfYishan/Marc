"""Compatibility wrapper preserving the original multipass default and layout."""
from .optimizer import MarcFused


class C51Fused(MarcFused):
    def __init__(self, params, lr=1e-3, beta=.9, rho=.999, eps2=1e-16,
                 wd=0., alpha=.5, tau=2., single_pass=False, guided=False,
                 *, weight_decay=None):
        super().__init__(params, lr, beta, rho, eps2, weight_decay or 0., alpha, tau,
                         single_pass, guided, wd=wd if wd else None)

    def _rows(self, p):
        if p.ndim == 3 and p.shape[0] == 1:
            return p.shape[1]
        return super()._rows(p)
