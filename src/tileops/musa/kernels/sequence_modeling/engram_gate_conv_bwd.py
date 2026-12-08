"""MUSA Engram GateConv backward, with one device kernel per stage."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.autotune import TUNING_FATAL
from tileops._kernels.sequence_modeling.engram.call_spec import CONV_KERNEL_SIZE
from tileops._kernels.sequence_modeling.engram.gate_conv_bwd import (
    EngramGateConvBwdKernel as _EngramGateConvBwdKernel,
)
from tileops._kernels.tiling import ALIGNMENT, align_up


@functools.lru_cache(maxsize=32)
def _musa_engram_gate_conv_bwd_kernel(M, seq_len, d, dtype, run_len):
    accum_dtype = "float"
    d_padded = align_up(d, ALIGNMENT)
    KS = CONV_KERNEL_SIZE
    tokens = M * seq_len
    token_runs = -(-tokens // run_len)

    @tilelang.jit(compile_flags=["-O3", "-DENABLE_BF16"])
    def _stage_0(threads):
        @T.prim_func
        def main(
            drms_w_h: T.Tensor((d_padded,), accum_dtype),
            drms_w_v: T.Tensor((d_padded,), accum_dtype),
            dconv_w: T.Tensor((KS, d_padded), accum_dtype),
        ):
            with T.Kernel(1, threads=threads) as (bx,):
                for j in T.Parallel(d_padded):
                    drms_w_h[j] = 0.0
                    drms_w_v[j] = 0.0
                if token_runs > 1:
                    for p, j in T.Parallel(KS, d_padded):
                        dconv_w[p, j] = 0.0

        return main

    @tilelang.jit(compile_flags=["-O3", "-DENABLE_BF16"])
    def _stage_1(threads):
        @T.prim_func
        def main(
            dY: T.Tensor((M, seq_len, d_padded), dtype),
            rms_w_v: T.Tensor((d_padded,), dtype),
            conv_w: T.Tensor((KS, d_padded), dtype),
            vhat: T.Tensor((M, seq_len, d_padded), dtype),
            rrms_v: T.Tensor((M, seq_len), accum_dtype),
            dvhat_buf: T.Tensor((M, seq_len, d_padded), accum_dtype),
        ):
            with T.Kernel(seq_len, M, threads=threads) as (bx, by):
                dy_local = T.alloc_fragment((d_padded,), accum_dtype)
                conv_out = T.alloc_fragment((d_padded,), accum_dtype)
                d_silu = T.alloc_fragment((d_padded,), accum_dtype)

                bid = by
                tid = bx

                for j in T.Parallel(d_padded):
                    dy_local[j] = T.cast(dY[bid, tid, j], accum_dtype)

                for j in T.Parallel(d_padded):
                    conv_out[j] = 0.0
                for p in T.serial(KS):
                    src_t = tid - (KS - 1) + p
                    for j in T.Parallel(d_padded):
                        raw_val = T.if_then_else(
                            src_t >= 0,
                            T.cast(vhat[bid, src_t, j], accum_dtype),
                            0.0,
                        )
                        src_rrms = T.if_then_else(
                            src_t >= 0,
                            rrms_v[bid, src_t],
                            0.0,
                        )
                        normed = raw_val * src_rrms * T.cast(rms_w_v[j], accum_dtype)
                        conv_out[j] += T.cast(conv_w[p, j], accum_dtype) * normed

                for j in T.Parallel(d_padded):
                    sig = 1.0 / (1.0 + T.exp(-conv_out[j]))
                    d_silu[j] = dy_local[j] * (sig + conv_out[j] * sig * (1.0 - sig))

                for j in T.Parallel(d_padded):
                    dvhat_buf[bid, tid, j] = d_silu[j]

        return main

    @tilelang.jit(compile_flags=["-O3", "-DENABLE_BF16"])
    def _stage_2(threads):
        @T.prim_func
        def main(
            rms_w_v: T.Tensor((d_padded,), dtype),
            vhat: T.Tensor((M, seq_len, d_padded), dtype),
            rrms_v: T.Tensor((M, seq_len), accum_dtype),
            dconv_w: T.Tensor((KS, d_padded), accum_dtype),
            dvhat_buf: T.Tensor((M, seq_len, d_padded), accum_dtype),
        ):
            with T.Kernel(KS, token_runs, threads=threads) as (bx, by):
                dconv_local = T.alloc_fragment((d_padded,), accum_dtype)
                p = bx
                T.clear(dconv_local)
                for i in T.serial(run_len):
                    token_live = by * run_len + i < tokens
                    token = T.min(by * run_len + i, tokens - 1)
                    tok_b = token // seq_len
                    tok_t = token % seq_len
                    src_t = tok_t - (KS - 1) + p
                    src_live = src_t >= 0
                    src_rrms = T.if_then_else(src_live, rrms_v[tok_b, T.max(src_t, 0)], 0.0)
                    for j in T.Parallel(d_padded):
                        raw_val = T.if_then_else(
                            src_live, T.cast(vhat[tok_b, T.max(src_t, 0), j], accum_dtype), 0.0
                        )
                        normed = raw_val * src_rrms * T.cast(rms_w_v[j], accum_dtype)
                        dconv_local[j] += T.if_then_else(
                            token_live, dvhat_buf[tok_b, tok_t, j] * normed, 0.0
                        )
                if token_runs > 1:
                    for j in T.Parallel(d_padded):
                        T.atomic_add(dconv_w[p, j], dconv_local[j])
                else:
                    for j in T.Parallel(d_padded):
                        dconv_w[p, j] = dconv_local[j]

        return main

    @tilelang.jit(compile_flags=["-O3", "-DENABLE_BF16"])
    def _stage_3(threads):
        @T.prim_func
        def main(
            dY: T.Tensor((M, seq_len, d_padded), dtype),
            rms_w_v: T.Tensor((d_padded,), dtype),
            conv_w: T.Tensor((KS, d_padded), dtype),
            vhat: T.Tensor((M, seq_len, d_padded), dtype),
            rrms_v: T.Tensor((M, seq_len), accum_dtype),
            drms_w_v: T.Tensor((d_padded,), accum_dtype),
            dvhat_buf: T.Tensor((M, seq_len, d_padded), accum_dtype),
            dvhat_out: T.Tensor((M, seq_len, d_padded), accum_dtype),
        ):
            with T.Kernel(seq_len, M, threads=threads) as (bx, by):
                d_vnorm = T.alloc_fragment((d_padded,), accum_dtype)
                dvhat_local = T.alloc_fragment((d_padded,), accum_dtype)
                vhat_local = T.alloc_fragment((d_padded,), accum_dtype)
                vhat_2d = T.alloc_fragment((1, d_padded), accum_dtype)
                dot_2d = T.alloc_fragment((1, d_padded), accum_dtype)
                dot_sum = T.alloc_fragment((1,), accum_dtype)

                bid = by
                tid = bx

                for j in T.Parallel(d_padded):
                    d_vnorm[j] = 0.0
                for p in T.serial(KS):
                    dst_t = tid + (KS - 1) - p
                    for j in T.Parallel(d_padded):
                        d_si = T.if_then_else(
                            (dst_t >= 0) * (dst_t < seq_len),
                            dvhat_buf[bid, dst_t, j],
                            0.0,
                        )
                        d_vnorm[j] += T.cast(conv_w[p, j], accum_dtype) * d_si

                rrms_v_val = rrms_v[bid, tid]
                for j in T.Parallel(d_padded):
                    vhat_local[j] = T.cast(vhat[bid, tid, j], accum_dtype)
                    vhat_2d[0, j] = vhat_local[j]

                for j in T.Parallel(d_padded):
                    T.atomic_add(
                        drms_w_v[j],
                        d_vnorm[j] * vhat_local[j] * rrms_v_val,
                    )

                for j in T.Parallel(d_padded):
                    dot_2d[0, j] = vhat_local[j] * T.cast(rms_w_v[j], accum_dtype) * d_vnorm[j]
                T.reduce_sum(dot_2d, dot_sum, dim=1)

                for j in T.Parallel(d_padded):
                    dvhat_local[j] = rrms_v_val * T.cast(rms_w_v[j], accum_dtype) * d_vnorm[
                        j
                    ] - rrms_v_val * rrms_v_val * rrms_v_val * vhat_local[j] * dot_sum[0] / float(d)

                for j in T.Parallel(d_padded):
                    dvhat_local[j] += T.cast(dY[bid, tid, j], accum_dtype)

                for j in T.Parallel(d_padded):
                    dvhat_out[bid, tid, j] = dvhat_local[j]

        return main

    @tilelang.jit(compile_flags=["-O3", "-DENABLE_BF16"])
    def _stage_4(threads):
        @T.prim_func
        def main(
            H: T.Tensor((M, seq_len, d_padded), dtype),
            k: T.Tensor((M, seq_len, d_padded), dtype),
            v: T.Tensor((M, seq_len, d_padded), dtype),
            rms_w_h: T.Tensor((d_padded,), dtype),
            alpha: T.Tensor((M, seq_len), accum_dtype),
            rrms_h: T.Tensor((M, seq_len), accum_dtype),
            rrms_k: T.Tensor((M, seq_len), accum_dtype),
            dH: T.Tensor((M, seq_len, d_padded), dtype),
            dk: T.Tensor((M, seq_len, d_padded), dtype),
            dv: T.Tensor((M, seq_len, d_padded), dtype),
            drms_w_h: T.Tensor((d_padded,), accum_dtype),
            dvhat_out: T.Tensor((M, seq_len, d_padded), accum_dtype),
        ):
            with T.Kernel(seq_len, M, threads=threads) as (bx, by):
                dvhat_local = T.alloc_fragment((d_padded,), accum_dtype)
                v_local = T.alloc_fragment((d_padded,), accum_dtype)
                h_local = T.alloc_fragment((d_padded,), accum_dtype)
                k_local = T.alloc_fragment((d_padded,), accum_dtype)
                h_norm_local = T.alloc_fragment((d_padded,), accum_dtype)
                k_norm_local = T.alloc_fragment((d_padded,), accum_dtype)
                dh_local = T.alloc_fragment((d_padded,), accum_dtype)
                dk_local = T.alloc_fragment((d_padded,), accum_dtype)
                dv_local = T.alloc_fragment((d_padded,), accum_dtype)

                dalpha_2d = T.alloc_fragment((1, d_padded), accum_dtype)
                dalpha_sum = T.alloc_fragment((1,), accum_dtype)
                dot_h_2d = T.alloc_fragment((1, d_padded), accum_dtype)
                dot_h_sum = T.alloc_fragment((1,), accum_dtype)
                dot_k_2d = T.alloc_fragment((1, d_padded), accum_dtype)
                dot_k_sum = T.alloc_fragment((1,), accum_dtype)

                bid = by
                tid = bx

                for j in T.Parallel(d_padded):
                    dvhat_local[j] = dvhat_out[bid, tid, j]
                    v_local[j] = T.cast(v[bid, tid, j], accum_dtype)
                    h_local[j] = T.cast(H[bid, tid, j], accum_dtype)
                    k_local[j] = T.cast(k[bid, tid, j], accum_dtype)

                alpha_val = alpha[bid, tid]
                rrms_h_val = rrms_h[bid, tid]
                rrms_k_val = rrms_k[bid, tid]

                for j in T.Parallel(d_padded):
                    dalpha_2d[0, j] = dvhat_local[j] * v_local[j]
                    dv_local[j] = alpha_val * dvhat_local[j]
                T.reduce_sum(dalpha_2d, dalpha_sum, dim=1)

                ddot_val = dalpha_sum[0] * alpha_val * (1.0 - alpha_val) / T.sqrt(float(d))

                for j in T.Parallel(d_padded):
                    h_norm_local[j] = h_local[j] * rrms_h_val * T.cast(rms_w_h[j], accum_dtype)
                    k_norm_local[j] = k_local[j] * rrms_k_val * T.cast(rms_w_h[j], accum_dtype)

                for j in T.Parallel(d_padded):
                    dot_h_2d[0, j] = (
                        h_local[j] * T.cast(rms_w_h[j], accum_dtype) * ddot_val * k_norm_local[j]
                    )
                T.reduce_sum(dot_h_2d, dot_h_sum, dim=1)
                for j in T.Parallel(d_padded):
                    dh_local[j] = rrms_h_val * T.cast(
                        rms_w_h[j], accum_dtype
                    ) * ddot_val * k_norm_local[j] - rrms_h_val * rrms_h_val * rrms_h_val * h_local[
                        j
                    ] * dot_h_sum[0] / float(d)

                for j in T.Parallel(d_padded):
                    T.atomic_add(
                        drms_w_h[j],
                        ddot_val * k_norm_local[j] * h_local[j] * rrms_h_val,
                    )

                for j in T.Parallel(d_padded):
                    dot_k_2d[0, j] = (
                        k_local[j] * T.cast(rms_w_h[j], accum_dtype) * ddot_val * h_norm_local[j]
                    )
                T.reduce_sum(dot_k_2d, dot_k_sum, dim=1)
                for j in T.Parallel(d_padded):
                    dk_local[j] = rrms_k_val * T.cast(
                        rms_w_h[j], accum_dtype
                    ) * ddot_val * h_norm_local[j] - rrms_k_val * rrms_k_val * rrms_k_val * k_local[
                        j
                    ] * dot_k_sum[0] / float(d)

                for j in T.Parallel(d_padded):
                    T.atomic_add(
                        drms_w_h[j],
                        ddot_val * h_norm_local[j] * k_local[j] * rrms_k_val,
                    )

                for j in T.Parallel(d_padded):
                    dH[bid, tid, j] = T.cast(dh_local[j], dtype)
                    dk[bid, tid, j] = T.cast(dk_local[j], dtype)
                    dv[bid, tid, j] = T.cast(dv_local[j], dtype)

        return main

    return _stage_0, _stage_1, _stage_2, _stage_3, _stage_4


class MusaEngramGateConvBwdKernel(_EngramGateConvBwdKernel):
    def autotune(self, warmup=10, rep=20):
        from tilelang.profiler import do_bench

        device = torch.device("musa", self.device_index)
        dtype = getattr(torch, self.dtype_str)
        shape = (self.M, self.seq_len, self.d_padded)
        inputs = [torch.randn(shape, device=device, dtype=dtype) for _ in range(4)]
        inputs.extend(torch.ones(self.d_padded, device=device, dtype=dtype) for _ in range(2))
        inputs.append(torch.randn(CONV_KERNEL_SIZE, self.d_padded, device=device, dtype=dtype))
        inputs.append(torch.randn(shape, device=device, dtype=dtype))
        inputs.extend(
            torch.ones(self.M, self.seq_len, device=device, dtype=torch.float32) for _ in range(4)
        )
        best_time = float("inf")
        best_config = None
        for config in self.tuning_candidates(self.autotune_configs):
            try:
                program = self._compile(config)
                elapsed = do_bench(
                    lambda compiled=program: compiled(*inputs), warmup=warmup, rep=rep
                )
                if elapsed < best_time:
                    best_time = elapsed
                    best_config = config
            except TUNING_FATAL:
                raise
            except Exception:
                continue
        if best_config is None:
            raise RuntimeError("No valid MUSA Engram backward autotune configuration")
        self._publish(best_config, self._compile)

    def _compile(self, cfg):
        stages = _musa_engram_gate_conv_bwd_kernel(
            self.M,
            self.seq_len,
            self.d,
            self.dtype_str,
            self._run_len(self.M * self.seq_len, self.sm_count),
        )
        programs = tuple(stage(cfg["threads"]) for stage in stages)

        def launch(dY, H, k, v, rms_w_h, rms_w_v, conv_w, vhat, alpha, rrms_h, rrms_k, rrms_v):
            shape = (self.M, self.seq_len, self.d_padded)
            dH = torch.empty(shape, dtype=self.dtype, device=dY.device)
            dk = torch.empty_like(dH)
            dv = torch.empty_like(dH)
            drms_w_h = torch.empty((self.d_padded,), dtype=torch.float32, device=dY.device)
            drms_w_v = torch.empty_like(drms_w_h)
            dconv_w = torch.empty(
                (CONV_KERNEL_SIZE, self.d_padded), dtype=torch.float32, device=dY.device
            )
            dvhat_buf = torch.empty(shape, dtype=torch.float32, device=dY.device)
            dvhat_out = torch.empty_like(dvhat_buf)
            programs[0](drms_w_h, drms_w_v, dconv_w)
            programs[1](dY, rms_w_v, conv_w, vhat, rrms_v, dvhat_buf)
            programs[2](rms_w_v, vhat, rrms_v, dconv_w, dvhat_buf)
            programs[3](dY, rms_w_v, conv_w, vhat, rrms_v, drms_w_v, dvhat_buf, dvhat_out)
            programs[4](H, k, v, rms_w_h, alpha, rrms_h, rrms_k, dH, dk, dv, drms_w_h, dvhat_out)
            return dH, dk, dv, drms_w_h, drms_w_v, dconv_w

        return launch

    def __init__(self, M, seq_len, d, dtype, sm_count, config=None):
        self.M = M
        self.seq_len = seq_len
        self.sm_count = sm_count
        super().__init__(M, seq_len, d, dtype, sm_count, config)
