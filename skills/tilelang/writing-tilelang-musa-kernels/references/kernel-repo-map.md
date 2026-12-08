## TileLang MUSA kernel repo map

Use this file to jump directly to likely kernel code, tests, and benchmarks in this repo.

## Kernel-heavy test areas

Basic GEMM, TME, and stage experiments:

- `musa_tests/basic/addk_tme.py`
- `musa_tests/basic/mm_mma_stage_num1.py`
- `musa_tests/basic/mm_mma_stage_num3.py`
- `musa_tests/basic/bench_mm_mma_stage_num3.py`
- `musa_tests/basic/sqmma_trans_b.py`
- `musa_tests/basic/warp_specialize_copy_0_gemm_1.py`

Benchmark entries:

- `musa_tests/benchmark/test_ldsm_mma_perf.py`
- `musa_tests/benchmark/test_tme_mma_perf.py`

SQMMA legality sweeps:

- `musa_tests/ldsm_sqmma/`
- `musa_tests/tme_sqmma/`

Quant paths:

- `musa_tests/quant/tilelang_quant_unified.py`
- `musa_tests/quant/test_tilelang_quant_unified.py`
- `musa_tests/quant/benchmark_tilelang_quant.py`
- `musa_tests/quant/torch_quant.py`
- `musa_tests/dsa_test/act_quant_kernel.py`

Attention-style kernels:

- `musa_tests/flash_attention/`
- `musa_tests/linear_attention/`
- `musa_tests/dsa_test/`
- `musa_tests/nsa_test/`

## Repo implementation anchors

TileLang-side patterns:

- `tilelang/primitives/gemm/gemm_mma.py`
- `tilelang/intrinsics/mma_layout.py`
- `tilelang/transform/__init__.py`
- `tilelang/transform/pass_config.py`

Backend and template anchors:

- `src/tl_templates/musa/gemm_mma.h`
- `src/tl_templates/musa/gemm_mp31.h`
- `src/tl_templates/musa/barrier.h`
- `src/layout/gemm_layouts.cc`
