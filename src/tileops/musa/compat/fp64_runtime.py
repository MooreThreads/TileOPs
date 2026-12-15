"""Narrow compatibility for FP64 reference operations on the MUSA 5.3 stack."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from functools import lru_cache

import torch

_MUSA_ERROR_NOT_SUPPORTED = 36


@lru_cache(maxsize=1)
def _runtime():
    """Return the two last-error functions, or ``None`` outside a MUSA install."""
    try:
        runtime = ctypes.CDLL("libmusart.so.5")
    except OSError:
        return None
    try:
        peek = runtime.musaPeekAtLastError
        get = runtime.musaGetLastError
    except AttributeError:
        return None
    for function in (peek, get):
        function.argtypes = []
        function.restype = ctypes.c_int
    return peek, get


def call_fp64_reference[T](function: Callable[..., T], *args, **kwargs) -> T:
    """Call an FP64 MUSA reference operation and clear one known stale status.

    On the affected Toolkit 5.3/runtime combination, the FP64 matmul and triangular
    solve paths can return a valid result while leaving ``MUSA_ERROR_NOT_SUPPORTED``
    (36) as the runtime's last-error value. The next unrelated MUSA operation then
    reports that stale value. This adapter is deliberately limited to eager reference
    calls whose first two arguments are FP64 MUSA tensors. Existing errors, exceptions,
    synchronization failures, and every status other than 36 remain visible.
    """
    tensors = args[:2]
    if (
        len(tensors) < 2
        or any(not isinstance(value, torch.Tensor) for value in tensors)
        or any(value.device.type != "musa" or value.dtype != torch.float64 for value in tensors)
        or getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)()
    ):
        return function(*args, **kwargs)

    functions = _runtime()
    if functions is None:
        return function(*args, **kwargs)
    peek, get = functions
    before = peek()
    result = function(*args, **kwargs)
    if before == 0 and peek() == _MUSA_ERROR_NOT_SUPPORTED:
        # A real launch/synchronization failure still raises here. If synchronization
        # succeeds, get() consumes exactly the stale status for the next operation.
        torch.musa.synchronize()
        cleared = get()
        if cleared != _MUSA_ERROR_NOT_SUPPORTED:
            raise RuntimeError(f"unexpected MUSA last-error transition: {cleared}")
    return result
