# S5000 MCU calibration

This note records the MP31/S5000 measurements used to populate
[src/tileops/perf/profiles/mthreads/S5000.yaml](../../src/tileops/perf/profiles/mthreads/S5000.yaml).
The measurements were run on 2026-09-04 with Moore Perf Compute (MCU) 1.3.0.

The device was an MTT S5000 with 60 MPs. Process-local device 0 was used
without MUSA_VISIBLE_DEVICES remapping. The PyTorch MUSA runtime was MUSA
4.3.5 (libmusart.so.4); /usr/local/musa points to 5.2.0 on this host, so the
runtime path was selected explicitly instead of changing that symlink.

## Probe sources

The one-shot probes are kept in the repository:

- [ddr_mcu_probe.mu](../../benchmarks/hardware/memory/ddr_mcu_probe.mu)
  launches exactly one copy, triad, read, or write kernel.
- [fp32_mcu_probe.mu](../../benchmarks/hardware/compute/fp32_mcu_probe.mu)
  launches a scalar FP32 FMA kernel and optionally measures it with MUSA
  events.

Compile them for MP31 with the matching runtime/toolchain:

```bash
/usr/local/musa-4.3.5/bin/mcc -O3 -mtgpu \
  --musa-path=/usr/local/musa-4.3.5 \
  --offload-arch=mp_31 \
  -o /tmp/s5000_ddr_mcu_probe \
  benchmarks/hardware/memory/ddr_mcu_probe.mu

/usr/local/musa-4.3.5/bin/mcc -O3 -mtgpu \
  --musa-path=/usr/local/musa-4.3.5 \
  --offload-arch=mp_31 \
  -o /tmp/s5000_fp32_mcu_probe \
  benchmarks/hardware/compute/fp32_mcu_probe.mu
```

Use this runtime prefix for the compiled probes and MCU:

```bash
export S5000_MUSA_LD=/usr/local/musa-4.3.5/lib
```

## DDR measurement

The nominal DDR roof used by the profile is:

```text
20,000 MHz x (640 bit / 8) = 1,600 GB/s = 1.6e12 byte/s
```

For each mode, MCU collected:

```text
ddr__throughput.avg.pct_of_peak_sustained_elapsed
ddr__throughput.avg.peak_sustained_elapsed
ddr__bandwidth.avg
ddr__bytes.sum.per_second
ddr__read_bytes.sum.per_second
ddr__write_bytes.sum.per_second
```

Run one mode as follows, repeating the command three times with distinct
output paths:

```bash
LD_LIBRARY_PATH="$S5000_MUSA_LD" mcu -f --devices 0 \
  --dump-mode normal \
  --metrics \
  'ddr__throughput.avg.pct_of_peak_sustained_elapsed,ddr__throughput.avg.peak_sustained_elapsed,ddr__bandwidth.avg,ddr__bytes.sum.per_second,ddr__read_bytes.sum.per_second,ddr__write_bytes.sum.per_second' \
  -o /tmp/s5000_ddr_read.mcu-rep \
  -k ddr_read --kernel-name-base function -c 1 \
  /tmp/s5000_ddr_mcu_probe read 512
```

The 512 argument is the working-set size in MiB. It is larger than the
reported 60 MiB L2, so the measurement exercises DDR rather than only cache.
Use copy, triad, read, and write in both -k and the probe argument.

The median ddr\_\_bytes.sum.per_second over three captures was:

| mix   | median physical rate | rate / 1.6e12 |
| ----- | -------------------: | ------------: |
| copy  |       1.31849e12 B/s |        0.8241 |
| triad |       1.36307e12 B/s |        0.8519 |
| read  |       1.43914e12 B/s |        0.8995 |
| write |       1.39458e12 B/s |        0.8716 |

MCU also reported ddr\_\_bandwidth.avg=1.536e12 B/s and DDR frequency 1.20 GHz.
The profile keeps the schema key hbm for compatibility with the existing
Roofline reader, but this is physically S5000 DDR.

The profile values are therefore:

```yaml
hbm:
  theoretical: 1600e9
  calibration: 0.8995
  calibration_mixes: {copy: 0.8241, triad: 0.8519, read: 0.8995, write: 0.8716}
```

calibration is the maximum mix ratio, not the MCU percentage field. The
absolute bytes-per-second metric is used for the profile calculation.

## Scalar FP32 re-test

The first scalar FP32 value (calibration: 0.1115) was rejected. It was
computed from the MCU-derived mp\_\_fp32_throughput.avg alone. Investigation
found that the first probe placed #pragma unroll 32 on a loop whose trip count
was a runtime argument. That made the compiler-generated loop and the MCU
instruction accounting ambiguous; the old MCU capture counted only about
2.5e6 ALU instructions, so it was not suitable for a FLOP calibration.

The corrected probe removes that outer unroll pragma. A corresponding MCU
capture reported (the derived MCU throughput is diagnostic only):

```text
mp__fp32_peak_throughput.avg       28.672e12 FLOP/s at 1.75 GHz nominal
mp__fp32_throughput.avg             1.696869e12 FLOP/s (MCU-derived)
mp__inst_executed_pipe_alu.sum     7.687872e7 instructions
mp__cycles_elapsed.max              10,811,541 cycles
mp__freq.avg                        1.75 GHz in this capture
```

The event mode was run with iters=20000, blocks=240, ILP=32, five runs of
50 timed launches per run:

```bash
LD_LIBRARY_PATH="$S5000_MUSA_LD" \
  /tmp/s5000_fp32_mcu_probe 20000 240 32 50
```

The median sustained result was 14.0009 TFLOP/s. The earlier calculation used
MCU's 28.672e12 value as the scalar roof and produced 0.4883. That was
rejected: the value is exactly 2x the scalar roof implied by the independently
observed TCE relationship (229.376e12 / 16 = 14.336e12), while the scalar FMA
probe stably reaches about 14 TFLOP/s. The MP31 FP32 heuristic also uses
64-wide tiles (versus 128-wide FP16), consistent with this scalar path.

Use the inferred scalar nominal roof 14.336e12 FLOP/s for this profile entry:

```text
14.0009 / 14.336 = 0.9766
```

The MCU mp\_\_fp32_throughput.avg value is retained as a diagnostic only: its
derived instruction-throughput value does not match the event FLOP/s
definition for this FMA probe. The event sweep scaled from 1,000 to 20,000
iterations at roughly 14 TFLOP/s and produced changing checksums, confirming
that the dynamic loop was not collapsed. The YAML calibration uses the known
FLOP count and independent MUSA event timing.

The resulting entry is:

```yaml
cuda_core:
  fp32:
    theoretical: 14.336e12
    calibration: 0.9766
```

## TCE/TF32 measurement

For FP32 matrix multiplication, MCU captured a kernel named
musa_asm_tf32...tce... and reported:

```text
mp__tc_fp32_peak_throughput.avg = 229.376e12 FLOP/s
```

A 12288 x 12288 FP32 GEMM was timed with eight warmups and six MUSA event
samples. Its median was approximately 219.66 TFLOP/s, giving:

```text
219.66 / 229.376 = 0.9576
```

Because profile.py maps a float32 contraction to tf32, this is recorded as:

```yaml
tensor_core:
  tf32:
    theoretical: 229.376e12
    calibration: 0.9576
```

This key records the observed MCU/TCE dispatch mode. It does not claim that
MP31 has the same bit-level TF32 representation as NVIDIA Ampere. FP16 and
BF16 tensor roofs remain unmeasured and are intentionally absent.

## Validation and status

The YAML was parsed and checked with:

```bash
git diff --check
LD_LIBRARY_PATH=/usr/local/musa-4.3.5/lib:... \
  PYTHONPATH=src pytest -q tests/test_profile.py
```

The focused profile test result was 4 passed. status remains scaffold, so
find_profile() does not automatically price reports with this partial profile
until the remaining dtype-specific roofs are filled.
