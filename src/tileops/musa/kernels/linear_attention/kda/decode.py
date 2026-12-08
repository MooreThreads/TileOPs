import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import LOG2E
from tileops._kernels.linear_attention.kda.decode import KDARecurrentDecodeFwdKernel
from tileops.musa.kernels.linear_attention.kda.mcc_programs import decode_program

_VALUE_TILE = 64
_VECTOR_WIDTH = 4
_THREADS = 128
_KEY_GROUPS = _THREADS // (_VALUE_TILE // _VECTOR_WIDTH)
_STATE_REGISTERS = 64


@functools.lru_cache(maxsize=16)
def _wide_decode(batch, heads, dim_k, dim_v, scale):
    dtype, accum = "bfloat16", "float32"
    width, vec, threads = _VALUE_TILE, _VECTOR_WIDTH, _THREADS
    column_groups = width // vec
    key_groups = threads // column_groups
    key_rows = dim_k // key_groups

    @tilelang.jit(out_idx=[-2, -1], compile_flags=["-O3", "-DENABLE_BF16", "--use_fast_math"])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((1, batch, heads, dim_k), dtype),
            k: T.Tensor((1, batch, heads, dim_k), dtype),
            v: T.Tensor((1, batch, heads, dim_v), dtype),
            g: T.Tensor((1, batch, heads, dim_k), dtype),
            beta: T.Tensor((1, batch, heads), dtype),
            h0: T.Tensor((batch, heads, dim_k, dim_v), accum),
            a_log: T.Tensor((1,), accum),
            dt_bias: T.Tensor((1,), accum),
            out: T.Tensor((1, batch, heads, dim_v), dtype),
            ht: T.Tensor((batch, heads, dim_k, dim_v), accum),
        ):
            with T.Kernel(dim_v // width, heads, batch, threads=threads) as (tile, head, seq):
                lane = T.get_thread_binding()
                group = lane // column_groups
                col = lane % column_groups * vec
                vbase = tile * width + col
                q_row = T.alloc_fragment((dim_k,), accum)
                k_row = T.alloc_fragment((dim_k,), accum)
                q_norm = T.alloc_fragment((1,), accum)
                k_norm = T.alloc_fragment((1,), accum)
                q_s = T.alloc_shared((dim_k,), accum)
                k_s = T.alloc_shared((dim_k,), accum)
                decay = T.alloc_shared((dim_k,), accum)
                partial = T.alloc_shared((key_groups, width), accum)
                delta = T.alloc_shared((width,), accum)
                saved = T.alloc_local((key_rows, vec), accum)
                reduced = T.alloc_local((vec,), accum)
                total = T.alloc_local((vec,), accum)

                for key in T.Parallel(dim_k):
                    query = T.cast(q[0, seq, head, key], accum)
                    weight = T.cast(k[0, seq, head, key], accum)
                    q_row[key] = query * query
                    k_row[key] = weight * weight
                    decay[key] = T.exp2(T.cast(g[0, seq, head, key], accum) * LOG2E)
                T.reduce_sum(q_row, q_norm, dim=0)
                T.reduce_sum(k_row, k_norm, dim=0)
                for key in T.Parallel(dim_k):
                    q_s[key] = (
                        T.cast(q[0, seq, head, key], accum) * T.rsqrt(q_norm[0] + 1e-6) * scale
                    )
                    k_s[key] = T.cast(k[0, seq, head, key], accum) * T.rsqrt(k_norm[0] + 1e-6)
                T.sync_threads()

                T.clear(reduced)
                for row in T.unroll(key_rows):
                    key = row * key_groups + group
                    for part in T.vectorized(vec):
                        saved[row, part] = h0[seq, head, key, vbase + part]
                    for part in T.unroll(vec):
                        saved[row, part] *= decay[key]
                        reduced[part] += saved[row, part] * k_s[key]
                for part in T.vectorized(vec):
                    partial[group, col + part] = reduced[part]
                T.sync_threads()
                if group == 0:
                    T.clear(total)
                    for other in T.unroll(key_groups):
                        for part in T.unroll(vec):
                            total[part] += partial[other, col + part]
                    for part in T.unroll(vec):
                        delta[col + part] = T.cast(beta[0, seq, head], accum) * (
                            T.cast(v[0, seq, head, vbase + part], accum) - total[part]
                        )
                T.sync_threads()

                T.clear(reduced)
                for row in T.unroll(key_rows):
                    key = row * key_groups + group
                    for part in T.unroll(vec):
                        saved[row, part] += k_s[key] * delta[col + part]
                        reduced[part] += saved[row, part] * q_s[key]
                    for part in T.vectorized(vec):
                        ht[seq, head, key, vbase + part] = saved[row, part]
                for part in T.vectorized(vec):
                    partial[group, col + part] = reduced[part]
                T.sync_threads()
                if group == 0:
                    T.clear(total)
                    for other in T.unroll(key_groups):
                        for part in T.unroll(vec):
                            total[part] += partial[other, col + part]
                    for part in T.vectorized(vec):
                        out[0, seq, head, vbase + part] = T.cast(total[part], dtype)

        return main

    return build()


class MusaKDARecurrentDecodeFwdKernel(KDARecurrentDecodeFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @staticmethod
    def _value_tile(blocks, dim_v, sm_count):
        return min(32, dim_v)

    def _compile(self, cfg):
        return decode_program(
            self.heads,
            self.value_heads,
            self.dim_k,
            self.dim_v,
            self.dtype_to_str(self.dtype),
            self.scale,
            self.l2norm,
            self.batch,
            self.value_tile,
            self.threads,
            gate_in_kernel=self.gate_in_kernel,
            has_dt_bias=self.has_dt_bias,
            lower_bound=self.lower_bound,
            state_v_first=self.state_v_first,
            pooled=self.pooled,
        )


class KDAWideDecodeFwdKernel(KDARecurrentDecodeFwdKernel):
    """Bandwidth-oriented decode for large batches with a K-major state."""

    devices = frozenset({"musa"})
    supported_archs = [31]
    general = False
    preferred_over = frozenset({"kda_recurrent_decode_musa"})

    @classmethod
    def refusal(cls, call):
        reason = super().refusal(call)
        if reason is not None:
            return reason
        state_registers = call.dim_k // _KEY_GROUPS * _VECTOR_WIDTH
        tiles = call.batch * call.value_heads * (call.dim_v // _VALUE_TILE)
        if not (
            tiles >= 32 * call.sm_count
            and call.heads == call.value_heads
            and call.dim_k % _KEY_GROUPS == 0
            and state_registers <= _STATE_REGISTERS
            and call.dim_v % _VALUE_TILE == 0
            and call.dtype == torch.bfloat16
            and call.has_initial_state
            and call.l2norm
            and not (call.varlen or call.gate_in_kernel or call.pooled or call.state_v_first)
        ):
            return "requires dense BF16, normalized Q/K, and non-pooled K-major state"
        return None

    @staticmethod
    def _value_tile(blocks, dim_v, device_index):
        return _VALUE_TILE

    def _compile(self, cfg):
        return _wide_decode(self.batch, self.heads, self.dim_k, self.dim_v, self.scale)
