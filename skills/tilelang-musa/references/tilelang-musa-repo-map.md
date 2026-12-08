## TileLang MUSA repo map for MUSA concepts

Use this file to jump from a MUSA concept to the likely implementation or test location in this repo.

## Runtime and backend entry points

- MUSA code generation:
  `src/target/codegen_musa.cc`
- MUSA runtime module:
  `src/target/rt_mod_musa.cc`
- MUSA intrinsic lowering:
  `src/target/intrin_rule_musa.cc`

## Template-layer implementation

- MUSA barrier helpers:
  `src/tl_templates/musa/barrier.h`
- Generic MUSA GEMM helpers:
  `src/tl_templates/musa/gemm.h`
- MUSA MMA helpers:
  `src/tl_templates/musa/gemm_mma.h`
- MP31-specific GEMM and SQMMA constraints:
  `src/tl_templates/musa/gemm_mp31.h`
- MP22-specific GEMM path:
  `src/tl_templates/musa/gemm_mp22.h`
- MUSA debug helpers:
  `src/tl_templates/musa/debug.h`

## Layout and transform logic

- GEMM layout and swizzle logic:
  `src/layout/gemm_layouts.cc`
- General swizzle representation:
  `src/layout/swizzle.cc`
  `src/layout/swizzle.h`
- Python transform API for MUSA barrier-related lowering:
  `tilelang/transform/__init__.py`
- Pass config toggle for SQMMA:
  `tilelang/transform/pass_config.py`

## Useful search anchors

Search these terms first:

- `alloc_barrier`
- `barrier_arrive`
- `barrier_wait`
- `make_sqmma_swizzled_layout`
- `use_swizzle`
- `SQMMA`
- `TME`
- `TL_DISABLE_SQMMA`

## Focused test areas

### TME, barrier, and basic kernel mechanics

- `musa_tests/basic/addk_tme.py`
- `musa_tests/basic/mm_mma_stage_num1.py`
- `musa_tests/basic/mm_mma_stage_num3.py`
- `musa_tests/basic/warp_specialize_copy_0_gemm_1.py`
- `musa_tests/new_features/test_tme_copy_barrier.py`

### SQMMA legality and layout-sensitive tests

- `musa_tests/ldsm_sqmma/`
- `musa_tests/tme_sqmma/`
- `musa_tests/basic/sqmma_trans_b.py`

### Performance microbenchmarks

- `musa_tests/benchmark/test_ldsm_mma_perf.py`
- `musa_tests/benchmark/test_tme_mma_perf.py`

### Model-style kernels

- `musa_tests/flash_attention/`
- `musa_tests/linear_attention/`
- `musa_tests/dsa_test/`
- `musa_tests/nsa_test/`

## Working pattern

If the user asks about a MUSA-specific issue, follow this order:

1. Load the relevant reference in this skill.
1. Open the matching implementation file above.
1. Open the closest `musa_tests/` reproducer or legality test.
1. Only then patch or review code.

This repo currently uses `musa_tests/` heavily for MUSA work. Do not assume the older `testing/musa/` layout is the active path unless the task explicitly points there.
