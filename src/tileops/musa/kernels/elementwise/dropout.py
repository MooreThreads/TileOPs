"""MUSA dropout kernels."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.elementwise.dropout import (
    DropoutKernel as _DropoutKernel,
)
from tileops._kernels.elementwise.dropout import _scaled
from tileops.musa.kernels.elementwise._base import MusaKernel

_VECTOR_BYTES = 16


@T.macro
def _apply_dropout(value, index, key, threshold, scale, dtype):
    """Mix the original uint32 counter, then compare in sign-bit-biased int32 order."""
    counter = T.cast(index, "uint32") * T.uint32(0x7FEB352D) + key
    mixed = (counter ^ (counter >> T.uint32(16))) * T.uint32(0x7FEB352D)
    mixed_again = (mixed ^ (mixed >> T.uint32(15))) * T.uint32(0x846CA68B)
    draw = mixed_again ^ (mixed_again >> T.uint32(16))
    return T.if_then_else(
        T.reinterpret(draw ^ T.uint32(0x80000000), "int32") >= threshold - 0x80000000,
        _scaled(value, scale, dtype),
        T.cast(0.0, dtype),
    )


@functools.lru_cache(maxsize=32)
def _make_hash_dropout_kernel(N, dtype, p, threads, num_per_thread, aligned):
    """Dropout with register-local vector transfers and a counter-based hash mask."""
    vector = _VECTOR_BYTES // (4 if dtype == "float32" else 2)
    scale = 1.0 / (1.0 - p) if p < 1.0 else 0.0
    threshold = int(p * (1 << 32)) & 0xFFFFFFFF

    @tilelang.jit(out_idx=[1])
    def kernel(threads, num_per_thread):
        block_size = threads * num_per_thread

        @T.prim_func
        def main(
            x: T.Tensor((N,), dtype),
            y: T.Tensor((N,), dtype),
            seed: T.int64,
            offset: T.int64,
        ):
            with T.Kernel(T.ceildiv(N, block_size), threads=threads) as bx:
                lane = T.get_thread_binding()
                values = T.alloc_local((vector,), dtype)
                key = T.cast(seed, "uint32") * T.uint32(0x9E3779B1) + T.cast(
                    offset, "uint32"
                ) * T.uint32(0x85EBCA77)
                if aligned and num_per_thread % vector == 0 and N % block_size == 0:
                    for group in T.unroll(num_per_thread // vector):
                        base = bx * block_size + (group * threads + lane) * vector
                        for item in T.vectorized(vector):
                            values[item] = x[base + item]
                        for item in T.unroll(vector):
                            values[item] = _apply_dropout(
                                values[item], base + item, key, threshold, scale, dtype
                            )
                        for item in T.vectorized(vector):
                            y[base + item] = values[item]
                else:
                    for item in T.unroll(num_per_thread):
                        index = bx * block_size + item * threads + lane
                        if index < N:
                            y[index] = _apply_dropout(x[index], index, key, threshold, scale, dtype)

        return main

    return kernel


class DropoutKernel(MusaKernel, _DropoutKernel):
    """Dropout over a hashed mask, with 16-byte transfers for aligned full tiles."""

    @property
    def default_config(self) -> dict:
        return {"threads": 256, "num_per_thread": 16}

    def _build_kernel(self, cfg: dict, aligned=True):
        return _make_hash_dropout_kernel(
            self.N_total,
            self.dtype_str,
            self.p,
            threads=cfg["threads"],
            num_per_thread=cfg["num_per_thread"],
            aligned=aligned,
        )

    def _compile(self, cfg: dict, aligned=True):
        return self._build_kernel(cfg, aligned)(cfg["threads"], cfg["num_per_thread"])

    def forward(self, x, seed, offset):
        flat = x.contiguous().reshape(-1)
        result = self.program(self._compile, flat.data_ptr() % _VECTOR_BYTES == 0)(
            flat, seed, offset
        )
        return result.reshape(x.shape)
