---
name: tileops-musa-status
description: Run the unified MUSA operator status sweeps and refresh the canonical record. Use when asked for the MUSA support status of operators, a full correctness/smoke tally, a full benchmark sweep, operator_status.json, why an operator is unsupported or below the 0.8x gate, which operators pass on the MUSA backend, how correctness or benchmark scope is chosen, or how to reproduce the numbers under docs/status/.
---

# TileOPs MUSA Operator Status

One infrastructure answers two questions about every operator in
`src/tileops/manifest` on a MUSA backend:

1. **Support** — does the operator's `smoke` correctness tier pass?
1. **Performance** — does its benchmark meet the `0.8x` gate against its baseline?

Both are driven by `python -m scripts.status.cli`, which writes resumable raw
evidence under `docs/status/runs/<run_id>/` and merges it into the canonical
`docs/status/operator_status.json` (rendered as `operator_status.md`). That JSON
is the single source of truth for MUSA support and benchmark data; the dated
`docs/reports/` directories are historical evidence and must not be read as
current.

## Read Path

- Full run and per-stage commands: `scripts/status/README.md`
- Correctness attribution rules: `scripts/status/attribution.py`
- Benchmark harness and JUnit properties: `benchmarks/report.py`, `benchmarks/conftest.py`
- Historical baseline for the performance rule: `docs/reports/post_rebase_20260828/performance/summary.json`

## Scope

- Both sweeps select the manifest operators with `status != "spec-only"`. The
  spec-only operators are `spec_only` in correctness and `not_run` in benchmark.
- **Correctness** runs each unique `source.test` file once, not each operator.
  Ownership is declared next to the test: `@pytest.mark.op("SoftmaxFwdOp")` names
  the operator(s) a case gates, and `@pytest.mark.infra` marks a case that
  asserts no operator contract. Inference is only a bootstrap for undeclared
  cases — params, then function body, then the function-name alias — and it
  records which signal decided each case. A candidate set is narrowed by the
  operators whose `source.test` is the case's file, but a signal that names
  exactly one operator is accepted outside that file. A shared case can attach to
  several operators, so one failure makes all of them `partial`.
  `python -m scripts.status.cli audit [--strict]` reports the per-signal coverage,
  the implemented operators no case resolves to, and the functions still awaiting
  a declaration.
- **Benchmark** runs each operator's `source.bench` function, but only when
  correctness admits it. `--require-correctness` defaults to `supported`, so
  `partial`, `failed`, `skipped`, and `no_cases` operators are not timed and are
  recorded `not_run` with the reason. A benchmark of an implementation whose
  correctness is unsettled is not a number about the operator; use
  `--require-correctness none` (or `supported_or_partial`) only for a
  diagnostic pass.

## Running

```bash
# Whole manifest, then the canonical record.
python -m scripts.status.cli all --devices 1,2,3,4,5,6 --require-complete

# One stage at a time, or a subset while iterating.
python -m scripts.status.cli correctness --devices 1,2,3,4,5,6
python -m scripts.status.cli benchmark   --devices 1,2,3,4,5,6
python -m scripts.status.cli correctness --ops RMSNormFwdOp,BmmFwdOp --devices 1
python -m scripts.status.cli benchmark --require-correctness none --devices 1
python -m scripts.status.cli build
python -m scripts.status.cli list
```

Runs are resumable: results are reused while the commit, the trees a sweep reads,
and the sweep code are unchanged. `build --require-complete` refuses to write the
canonical record unless every implemented operator has a correctness result and
every operator the correctness gate admits has a benchmark result, so a partial
local run cannot silently become the committed state.

## Environment

- The sweeps need a MUSA-capable GPU and the repository's MUSA environment. In
  the `tileops-nightly` container that is `/root/miniconda3/envs/tileops`, which
  already imports `tileops` from `src/`; the `tileops_benchmark` container has the
  MUSA stack installed directly.
- Shard across physical devices with `--devices`; each child gets its own
  `MUSA_VISIBLE_DEVICES`, TileLang cache, and temp tree, so concurrent children
  do not race. Check `mthreads-gmi` and pick idle devices before a full sweep.
- Never import torch in the orchestrator process; the sweeps probe the
  environment in a throwaway child for exactly that reason.

## Interpreting a Result

- Correctness: `supported` requires an `implemented` operator with at least one
  passing smoke case and no failing or unknown case. `partial` is the mixed
  case; `failed`, `skipped`, `no_cases`, `spec_only`, and `not_run` are the
  other reasons an operator is not supported. A green file does not support an
  operator whose own cases fail.
- Benchmark: `meets_80` requires median baseline ratio `>= 0.80` and every
  comparable row `>= 0.60`. `below_80`, `failed`, `incomplete`, `timeout`, and
  `no_comparable_reference` are the other outcomes; `not_run` covers a gate
  rejection.
- The `overall` column combines them: `supported` means correctness passes and
  the benchmark meets the gate; `correct_only` means correctness passes but the
  benchmark does not.

## Pitfalls

- **`tilelang_musa` version.** The published `0.1.12+musa.2` wheel lowers a
  shared→global `T.copy` to a TMA store the MUSA compiler rejects
  (`illegal CachePolicy!`), failing every kernel that takes that path. Build from
  `release_v0.1.12` source: `USE_MUSA=1 pip install -e . --no-build-isolation`
  after installing `cmake`, `ninja`, `scikit-build-core`, `cython`,
  `z3-solver`, and `patchelf`. The basesdk image builds it this way.
- **`mthreads-gmi` missing.** `benchmarks/report.py` reads it for the report's
  environment section; without it that section loses the driver and clock
  metadata (and the missing binary once crashed the whole benchmark session).
- **`git` "dubious ownership".** A repo mounted from a host uid but used as root
  needs `git config --global --add safe.directory <path>`; otherwise git-derived
  version strings and fingerprints silently fall back to stale values.
- **`flag_gems` has to match the MUSA triton in the image.** `constraints.txt`
  pins `flag_gems==5.0.2` — the newest PyPI release, and correct for the CUDA
  runner — but that version cannot be imported on MUSA. 5.0.2's `_mthreads`
  backend reads `triton.runtime.driver.active.utils.fill_2d_tma_descriptor` at
  module load, and MUSA triton 3.6 renamed it to `fill_tme_descriptor`. The
  `AttributeError` is not a `ModuleNotFoundError`, so `import_vendor_extra_lib`
  re-raises it as a `RuntimeError` and the whole package fails to import: every
  `flaggems_*` column goes with it, and nothing else notices, because a missing
  baseline costs the column and not the run. The v1.2.1 basesdk image bakes
  v5.3.6 (commit `3681588075ce95a4f7104e9b3295a68f68fcd75b`) from a wheel vendored
  in its build context, and installs `sqlalchemy` alongside it because flag_gems
  imports that at module load.
- **A `flag_gems` for the *dev* env is a different version.** The `tileops` conda
  env runs triton 3.2.0, and v5.3.6 needs `tl.map_elementwise`, which that triton
  does not have, so `import flag_gems` raises `AttributeError` there. v5.3.5 is
  the newest tag that does not use it, and is what that env carries.

## Refreshing the Record

The canonical record is committed. To refresh it, run both sweeps on a clean
checkout of the target commit, then `build --require-complete`, then commit
`docs/status/operator_status.json` and `docs/status/operator_status.md`
together. Do not hand-edit either file; edit the sweeps or the manifest instead.

## Troubleshooting

- A hung file: the correctness child runs under `--timeout-s` (default 900) and
  the benchmark child under 1800; a timeout kills the whole process group so the
  device is released. Check the run's `logs/` for the tail.
- Stale numbers: the result stamp did not match, so the file re-ran. If it keeps
  re-running, the tree is dirty; the fingerprint includes the tracked diff.
- A file fails collection: read `docs/status/runs/<run_id>/correctness/logs/`.
  Collection imports the test module, so an import-time MUSA error lands there.
