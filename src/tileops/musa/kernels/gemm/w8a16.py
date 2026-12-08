import tilelang
import tilelang.language as T
import torch

from tileops._kernels.gemm.w8a16 import QUANT_SCALE_BLOCK, BMMW8A16Kernel


@tilelang.jit(
    pass_configs={"tl.disable_warp_specialized": True},
    compile_flags=["-O3", "-DENABLE_BF16"],
)
def _bmm_w8a16_mp31(
    batch: int,
    rows: int,
    cols: int,
    width: int,
    splits: int,
):
    """Multiply BF16 activations with an FP8 weight tile dequantized in shared memory."""
    block_m = 64 if splits > 1 else 32
    block_n = 64
    block_k = QUANT_SCALE_BLOCK if splits > 1 else 64
    threads = 256 if splits > 1 else 128
    depth_tiles = width // block_k
    tiles_per_split = depth_tiles // splits
    result_dtype = "float32" if splits > 1 else "bfloat16"

    @T.prim_func
    def main(
        activation: T.Tensor((batch, rows, width), "bfloat16"),
        weight: T.Tensor((batch, cols, width), "float8_e4m3fn"),
        scale: T.Tensor(
            (batch, T.ceildiv(cols, QUANT_SCALE_BLOCK), width // QUANT_SCALE_BLOCK),
            "float32",
        ),
        out: T.Tensor((splits, batch, rows, cols), result_dtype),
    ):
        with T.Kernel(
            T.ceildiv(cols, block_n), T.ceildiv(rows, block_m), batch * splits, threads=threads
        ) as (col_tile, row_tile, batch_split):
            part = batch_split // batch
            item = batch_split % batch
            lhs = T.alloc_shared((block_m, block_k), "bfloat16")
            rhs = T.alloc_shared((block_n, block_k), "bfloat16")
            accum = T.alloc_fragment((block_m, block_n), "float32")
            row_start = row_tile * block_m
            col_start = col_tile * block_n
            T.clear(accum)
            for step in T.serial(tiles_per_split):
                k_start = (part * tiles_per_split + step) * block_k
                if rows % block_m == 0:
                    T.copy(
                        activation[
                            item, row_start : row_start + block_m, k_start : k_start + block_k
                        ],
                        lhs,
                        disable_tma=True,
                    )
                else:
                    for row, inner in T.Parallel(block_m, block_k):
                        lhs[row, inner] = T.if_then_else(
                            row_start + row < rows,
                            activation[item, row_start + row, k_start + inner],
                            T.bfloat16(0),
                        )
                for col, inner in T.Parallel(block_n, block_k):
                    rhs[col, inner] = T.if_then_else(
                        col_start + col < cols,
                        T.cast(weight[item, col_start + col, k_start + inner], "float32")
                        * scale[item, col_start // QUANT_SCALE_BLOCK, k_start // QUANT_SCALE_BLOCK],
                        T.float32(0),
                    )
                T.gemm(lhs, rhs, accum, transpose_B=True)
            if rows % block_m == 0 and cols % block_n == 0:
                T.copy(accum, out[part, item, row_start, col_start], disable_tma=True)
            else:
                for row, col in T.Parallel(block_m, block_n):
                    if row_start + row < rows and col_start + col < cols:
                        out[part, item, row_start + row, col_start + col] = accum[row, col]

    return main


@tilelang.jit(compile_flags=["-O3", "-DENABLE_BF16"])
def _sum_k_partials(splits: int, elements: int):
    """Reduce aligned FP32 planes and round the completed result to BF16."""
    threads = 256
    vector = 4
    block = threads * vector

    @T.prim_func
    def reduce(
        partials: T.Tensor((splits, elements), "float32"),
        out: T.Tensor((elements,), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(elements, block), threads=threads) as tile:
            base = tile * block + T.get_thread_binding() * vector
            accum = T.alloc_local((vector,), "float32")
            if base < elements:
                for offset in T.vectorized(vector):
                    accum[offset] = partials[0, base + offset]
                for part in T.unroll(1, splits):
                    for offset in T.vectorized(vector):
                        accum[offset] += partials[part, base + offset]
                for offset in T.vectorized(vector):
                    out[base + offset] = T.cast(accum[offset], "bfloat16")

    return reduce


class MusaBMMW8A16Kernel(BMMW8A16Kernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @property
    def default_config(self) -> dict:
        return {}

    def _split_count(self) -> int:
        """Split short output grids while capping FP32 scratch at 1/8 of the FP8 weight bytes."""
        if self.n % 64:
            return 1
        output_tiles = self.batch * tilelang.cdiv(self.m, 64) * (self.n // 64)
        depth_tiles = self.k // QUANT_SCALE_BLOCK
        max_partial_bytes_per_column = self.k // 8
        partial_bytes_per_column = self.m * 4
        for splits in (8, 4, 2):
            if (
                depth_tiles % splits == 0
                and depth_tiles // splits >= 4
                and self.batch * splits <= 65535
                and output_tiles <= 4 * self.sm_count
                and splits * partial_bytes_per_column <= max_partial_bytes_per_column
            ):
                return splits
        return 1

    def _compile_packed(self, _config: dict, splits: int):
        matmul = _bmm_w8a16_mp31(self.batch, self.m, self.n, self.k, splits)
        add = _sum_k_partials(splits, self.batch * self.m * self.n) if splits > 1 else None
        return matmul, add

    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if out is None:
            out = torch.empty((self.batch, self.m, self.n), device=a.device, dtype=a.dtype)
        packed = (
            out
            if out.is_contiguous()
            else torch.empty_like(out, memory_format=torch.contiguous_format)
        )
        splits = self._split_count()
        matmul, add = self.program(self._compile_packed, splits)
        if add is None:
            matmul(a.contiguous(), b, scale, packed.unsqueeze(0))
        else:
            partials = torch.empty((splits, *packed.shape), device=a.device, dtype=torch.float32)
            matmul(a.contiguous(), b, scale, partials)
            add(partials.flatten(1), packed.flatten())
        return out if packed is out else out.copy_(packed)
