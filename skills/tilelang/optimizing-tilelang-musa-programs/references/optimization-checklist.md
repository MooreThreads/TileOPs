# TileLang MUSA optimization checklist

## Immediate checklist

- Verify correctness first.
- Measure baseline and comparator in the same environment.
- Check launch shape for serialized logical axes.
- Check global memory volume and coalescing.
- Check vector load/store generation for bandwidth-bound paths.
- Check shared-memory layout, swizzle, and bank-conflict risk.
- Check register/shared-memory pressure before increasing tile size.
- Check SQMMA/TME path selection in generated code.
- Keep only improvements that hold on realistic shapes.

TODO: Expand with MUSA-specific thresholds, Moore Perf metrics, and known-good configs.
