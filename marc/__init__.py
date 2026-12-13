"""Marc — marginally additive residual correction for PyTorch."""

from .optimizer import Marc, MarcFused, MarcReference
from .c51_fused import C51Fused
from .c51_slim import C51Slim
from .extensions import MarcAdamMini, MarcAxis, MarcMuon

__all__ = [
    "Marc", "MarcReference", "MarcFused",
    "MarcAxis", "MarcAdamMini", "MarcMuon",
    "C51Slim", "C51Fused",
]
