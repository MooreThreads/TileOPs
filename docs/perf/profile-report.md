# Benchmark visual report

`pytest benchmarks/` writes `profile_run.log` as a Markdown report. The
visualizer turns that report into a self-contained HTML page and a static PNG,
without requiring matplotlib, Pillow, Plotly, or a GPU.

## Generate both outputs

Run this from the repository root after a benchmark:

```bash
python scripts/profile_report.py profile_run.log \
  --output profile_report.html \
  --png profile_report.png
```

The command writes:

- `profile_report.html` — responsive report with a log-log Roofline chart,
  arithmetic-intensity/achieved-performance points, effective and theoretical
  ceilings, bound/SOL annotations, and an expandable timing comparison.
- `profile_report.png` — dependency-free raster Roofline snapshot suitable for
  CI artifacts or sharing in a ticket.

Both output paths are optional. If omitted, they default to
`profile_report.html` and `profile_report.png` in the current directory.

## What the charts mean

The Roofline chart places each row with numeric `flops`, `bytes`, and timing
data at:

```text
arithmetic_intensity = flops / bytes
achieved_TFLOP/s = flops / (device_busy_ms * 1e-3) / 1e12
```

When a matching hardware profile is available, it overlays the HBM memory
roof and the operator's `compute_roof` ceiling. It also labels the dominant
bound and computes algorithmic SOL efficiency. `device_busy_ms` and
`latency_ms` themselves are copied from the benchmark rows; they are not
recomputed by the visualizer.

The HTML keeps the previous baseline comparison under a supplementary section.
A speedup there is shown when a TileOPs row and a non-TileOPs row have the same
operator and case parameters:

```text
speedup = baseline.device_busy_ms / tileops.device_busy_ms
```

Values above `1.00x` mean TileOPs is faster than the matched baseline. The
visualizer preserves the report's implementation tags and does not make a
performance acceptance decision.

## Hardware profile

The tool first tries to match the report's `GPU model` against the repository
profiles. If no match exists, it does not guess a ceiling; the measured points
remain visible and the report marks them as unpriced. Supply a repository-format
profile explicitly:

```bash
python scripts/profile_report.py profile_run.log \
  --profile src/tileops/perf/profiles/mthreads/S5000.yaml
```

For a one-off run, explicit nominal ceilings can be supplied instead. Replace
the values with ceilings for the actual hardware unit named by
`--compute-roof`; they are treated as both theoretical and effective, so they
are not a calibrated SOL acceptance result:

```bash
python scripts/profile_report.py profile_run.log \
  --hbm-tbps <hbm_tbps> \
  --compute-tflops <compute_tflops> \
  --compute-roof cuda_core.fp32
```

## Example for SiluAndMulFwdOp

```bash
TILEOPS_BACKEND=musa TILEOPS_TARGET=musa \
python -m pytest -q \
  benchmarks/ops/bench_binary_elementwise.py -m smoke -k silu_and_mul

python scripts/profile_report.py profile_run.log \
  --profile src/tileops/perf/profiles/mthreads/S5000.yaml \
  --output silu_and_mul_report.html \
  --png silu_and_mul_report.png
```

On an MTT S5000 validation run (2026-09-06), this produced six points for
`SiluAndMulFwdOp` (FP16/BF16 across TileOPs, torch-ref, and torch-compile).
The TileOPs points were approximately `1.074 TFLOP/s` at arithmetic intensity
`1.0`, with the memory roof selected as the dominant bound and an effective
SOL of about `74.6%`. The report was generated successfully as a self-contained
HTML file and a `1500 x 782` PNG. These values validate the visualization data
path; they are not a formal performance acceptance result.
