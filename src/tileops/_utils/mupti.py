"""MUPTI activity collection for timing MUSA calls.

The MUSA toolkit exposes the same activity API shape as CUPTI, but through
``libmupti.so`` and without a Python binding. The callbacks below record the kernel
intervals and the external correlation ids pushed by the timing loop, so the benchmark
layer can attribute each kernel to one iteration.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable
from typing import Any

import torch

_MUPTI: ctypes.CDLL | None = None
_BUFFERS: dict[int, ctypes.Array] = {}
_RECORDS: list[tuple[int, int, int]] = []
_EXTERNAL: dict[int, int] = {}
_BUFFER_SIZE = 8 * 1024 * 1024
_PREPARE_ID = 1 << 32
_REQUEST_CALLBACK: Any = None
_COMPLETE_CALLBACK: Any = None


class _Kernel(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("cache_config", ctypes.c_uint8),
        ("shared_memory_config", ctypes.c_uint8),
        ("registers", ctypes.c_uint16),
        ("partitioned_global_cache_requested", ctypes.c_uint32),
        ("partitioned_global_cache_executed", ctypes.c_uint32),
        ("start", ctypes.c_uint64),
        ("end", ctypes.c_uint64),
        ("completed", ctypes.c_uint64),
        ("device_id", ctypes.c_uint32),
        ("context_id", ctypes.c_uint32),
        ("stream_id", ctypes.c_uint32),
        ("grid_x", ctypes.c_int32),
        ("grid_y", ctypes.c_int32),
        ("grid_z", ctypes.c_int32),
        ("block_x", ctypes.c_int32),
        ("block_y", ctypes.c_int32),
        ("block_z", ctypes.c_int32),
        ("static_shared_memory", ctypes.c_int32),
        ("dynamic_shared_memory", ctypes.c_int32),
        ("local_memory_per_thread", ctypes.c_uint32),
        ("local_memory_total", ctypes.c_uint32),
        ("correlation_id", ctypes.c_uint32),
        ("grid_id", ctypes.c_int64),
        ("name", ctypes.c_void_p),
    ]


class _ExternalCorrelation(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("external_kind", ctypes.c_uint32),
        ("external_id", ctypes.c_uint64),
        ("correlation_id", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


_REQUEST = ctypes.CFUNCTYPE(
    None,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_size_t),
)
_COMPLETE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.c_size_t,
)


def _request(buffer, size, max_records) -> None:
    storage = ctypes.create_string_buffer(_BUFFER_SIZE)
    _BUFFERS[ctypes.addressof(storage)] = storage
    buffer[0] = ctypes.cast(storage, ctypes.POINTER(ctypes.c_uint8))
    size[0] = _BUFFER_SIZE
    max_records[0] = 0


def _complete(
    _context: ctypes.c_void_p,
    _stream_id: ctypes.c_uint32,
    buffer,
    _size: ctypes.c_size_t,
    valid_size: ctypes.c_size_t,
) -> None:
    try:
        record = ctypes.c_void_p()
        while _MUPTI.muptiActivityGetNextRecord(buffer, valid_size, ctypes.byref(record)) == 0:
            kind = ctypes.c_uint32.from_address(record.value).value
            if kind == 10:
                item = ctypes.cast(record, ctypes.POINTER(_Kernel)).contents
                _RECORDS.append((item.start, item.end, item.correlation_id))
            elif kind == 39:
                item = ctypes.cast(record, ctypes.POINTER(_ExternalCorrelation)).contents
                _EXTERNAL[item.correlation_id] = item.external_id
    finally:
        del _BUFFERS[ctypes.addressof(buffer.contents)]


def _load() -> ctypes.CDLL:
    global _MUPTI, _REQUEST_CALLBACK, _COMPLETE_CALLBACK
    if _MUPTI is not None:
        return _MUPTI
    from torch_musa.utils.musa_extension import MUSA_HOME

    root = MUSA_HOME or "/usr/local/musa"
    _MUPTI = ctypes.CDLL(os.path.join(root, "lib/libmupti.so"))
    _MUPTI.muptiActivityRegisterCallbacks.argtypes = [_REQUEST, _COMPLETE]
    _MUPTI.muptiActivityEnable.argtypes = [ctypes.c_uint32]
    _MUPTI.muptiActivityDisable.argtypes = [ctypes.c_uint32]
    _MUPTI.muptiActivityFlushAll.argtypes = [ctypes.c_uint32]
    _MUPTI.muptiActivityPushExternalCorrelationId.argtypes = [ctypes.c_uint32, ctypes.c_uint64]
    _MUPTI.muptiActivityPopExternalCorrelationId.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _MUPTI.muptiActivityGetNextRecord.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    _REQUEST_CALLBACK = _REQUEST(_request)
    _COMPLETE_CALLBACK = _COMPLETE(_complete)
    _MUPTI.muptiActivityRegisterCallbacks(_REQUEST_CALLBACK, _COMPLETE_CALLBACK)
    return _MUPTI


def collect_musa_mupti_repeats(
    run_one: Callable[[int], None],
    n_repeat: int,
    prepare_one: Callable[[int], None],
) -> tuple[list[dict[str, Any]], dict[int, int], int]:
    """Run *n_repeat* labelled calls and return their kernel intervals.

    Each iteration's kernels carry the external correlation id pushed around
    ``run_one``; ``prepare_one`` runs under ``_PREPARE_ID`` so the L2 flush is not
    attributed to an iteration.
    """
    lib = _load()
    _RECORDS.clear()
    _EXTERNAL.clear()
    for kind in (10, 39, 4, 5):
        lib.muptiActivityEnable(kind)
    try:
        for i in range(n_repeat):
            lib.muptiActivityPushExternalCorrelationId(3, _PREPARE_ID)
            prepare_one(i)
            lib.muptiActivityPopExternalCorrelationId(3, None)
            lib.muptiActivityPushExternalCorrelationId(3, i)
            run_one(i)
            torch.musa.synchronize()
            lib.muptiActivityPopExternalCorrelationId(3, None)
        lib.muptiActivityFlushAll(1)
    finally:
        for kind in (5, 4, 39, 10):
            lib.muptiActivityDisable(kind)

    kernels: list[dict[str, Any]] = []
    iteration_of: dict[int, int] = {}
    for start, end, correlation_id in _RECORDS:
        iteration = _EXTERNAL.get(correlation_id)
        if iteration is None or iteration == _PREPARE_ID:
            continue
        kernels.append(
            {
                "name": "musa_kernel",
                "start_ns": start,
                "end_ns": end,
                "correlation_id": iteration,
            }
        )
        iteration_of[iteration] = iteration
    return kernels, iteration_of, 0
