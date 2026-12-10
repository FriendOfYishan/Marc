"""Marc: Marginally Additive Residual Correction optimizer for PyTorch."""

from .c51_fused import C51Fused
from .c51_slim import C51Slim

Marc = C51Fused
MarcReference = C51Slim

__all__ = [
    "Marc",
    "MarcReference",
    "C51Fused",
    "C51Slim",
]

try:
    from .extensions import MarcAdamMini, MarcAxis, MarcMuon
    __all__ += ["MarcAxis", "MarcAdamMini", "MarcMuon"]
except Exception:
    pass
