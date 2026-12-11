"""Minimal pure-PyTorch stand-in for the parts of NVIDIA Transformer Engine that Cosmos-Predict2 imports (RMSNorm, attention, RoPE).
Semantics follow TE 1.13; numerics differ only at bf16 rounding level."""
from . import pytorch  # noqa: F401
