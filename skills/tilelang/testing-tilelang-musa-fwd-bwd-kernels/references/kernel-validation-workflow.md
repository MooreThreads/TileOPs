## TileLang MUSA kernel validation workflow

Use this file for correctness checks, benchmark structure, docker workflow, and quant-path maintenance.

## Validation order

For a kernel edit, validate in this order:

1. syntax or import sanity
1. tiny direct invocation
1. targeted correctness case against PyTorch or local reference
1. file-level test or script in docker
1. benchmark in docker

Do not start from the full benchmark table if a tiny reproducer can fail first.

## Docker workflow

Preferred patterns:

Syntax check:

```bash
docker exec tilelang_018_yunqiao bash -lc \
  'python -m py_compile <tilelang_musa>/path/to/file.py'
```

Tiny direct invocation:

```bash
docker exec tilelang_018_yunqiao bash -lc \
  'cd <tilelang_musa>/musa_tests/quant && python - <<\"PY\"
from tilelang_quant_unified import ...
...
PY'
```

Targeted pytest:

```bash
docker exec tilelang_018_yunqiao bash -lc \
  'cd <tilelang_musa>/musa_tests/quant && python -m pytest -q test_tilelang_quant_unified.py'
```

Benchmark:

```bash
docker exec tilelang_018_yunqiao bash -lc \
  'cd <tilelang_musa>/musa_tests/quant && python benchmark_tilelang_quant.py'
```

## Benchmark rules

- benchmark the canonical path, not a throwaway variant
- keep shapes, dtypes, and synchronization policy consistent between before and after
- prefer a focused benchmark when exploring a single optimization
- only keep optimizations that survive realistic shapes

## Quant workflow

Current canonical quant files:

- `musa_tests/quant/tilelang_quant_unified.py`
- `musa_tests/quant/benchmark_tilelang_quant.py`
- `musa_tests/quant/test_tilelang_quant_unified.py`
- `musa_tests/quant/torch_quant.py`

Rules:

- do not recreate deleted legacy files
- keep PyTorch reference semantics outside the kernel
- keep byte layout, scale logic, and benchmark harness separate

Smooth quant semantics in this repo:

1. compute mean along sequence dimension
1. subtract mean
1. quantize the centered tensor

Reference dimension note:

- BHND sequence dim is `2`
- BNHD sequence dim is `1`
