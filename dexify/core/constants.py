"""Device constants built once: small fixed tensors that the hot path multiplies with."""

from __future__ import annotations

import torch

_CACHE: dict[tuple, torch.Tensor] = {}


def const(values: tuple, like: torch.Tensor) -> torch.Tensor:
    """``like.new_tensor(values)`` without a host copy at every call: the tensor is built once per
    (device, dtype), so an eager hot path records into a CUDA graph and launches no pageable copy."""
    key = (tuple(values), like.device, like.dtype)
    if key not in _CACHE:
        _CACHE[key] = like.new_tensor(values)
    return _CACHE[key]
