# MUSA migration to lyc/1207

Source: `f5eddf08a5a1d8170ad106b301b9c080c90cdd71` (`master`).
Source upstream baseline: `9cb78fbfdcd003976eaaf870e51d061410047c97`.
Destination before migration: `6b0dc46e3e1c0636630e2d4c755b1edcccd84c8e`.

The migration carries all 564 files added by the source relative to its upstream
baseline, including 381 files under `src/tileops/musa/`, and applies its changes
to existing files. Destination-only changes are retained. This record is one
additional file.

## Integration

- Port the 18 shared-file changes. The nightly changes now live in
  `scripts/nightly/window.py` and `scripts/nightly/sol.py`, leaving
  `scripts/nightly_report.py` unchanged. In total, 19 pre-existing destination
  files are modified; none are deleted.
- Resolve overlapping changes in baseline imports, the transformers dependency,
  the TileLang lint, nightly reporting and compile-boundary tests.
- Retarget MUSA imports to the destination's split RoPE, batch normalization,
  FFT, attention and linear-attention modules. Read warp constants from the
  kernel constants module. Keep the MP31 grid limit in the MUSA module.
- Preserve the destination's latency fields when reading non-CUDA device facts.
  Include builtin builders in registry snapshots and rollback.
- Name PReLU and dropout builder parameters after their tuning configuration
  keys, since the destination no longer translates the old aliases.
- Update old smoke and baseline tests to current public APIs. Retain the
  standalone NeoX programs but remove unused wrappers whose base class was
  already absent from the source branch.
- Rebase `musa_dev/diff.md` onto the destination's original HEAD. Its checker
  now verifies the 19 shared-file changes, excluding added files as before.

## Validation

- Python AST parsing of the 421 migrated Python files passed.
- Static inspection found no missing directly imported shared module or symbol
  in the migrated MUSA Python sources. This does not validate runtime contracts.
- Ruff 0.14.13 check and formatting passed for migrated Python files and the two
  destination nightly modules.
- TileLang idiom lint passed for the MUSA sources and MUPTI module.
- 86 nightly-report and site tests passed.
- 137 backend-device-fact and TileLang-lint tests passed.
- `python musa_dev/check_diff.py` passed: 19 existing files changed.
- `git diff --check` passed before committing.

Tests above used `--noconftest` to run CPU checks independently of the repository's
GPU test setup. Full benchmark collection is blocked by Python 3.10 in this
environment (`lyc/1207` requires Python >=3.12). The installed TileLang is
`0.1.12+musa.2.git88091f99`; importing the MUSA backend fails because it lacks
`tilelang.musa.language`, which the migrated code needs. The MUSA driver also
fails initialization here. GPU correctness, compilation and performance remain
unverified and must be checked with the required Python/TileLang and MUSA device.
