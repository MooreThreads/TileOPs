# Repository-wide MUSA ops smoke inventory on the Q3 branch (2026-08-27)

## Scope

- Checkout: `q3-musa-50op-profile-20260824` at `c04a9856631a42dc743782a482b1f2f1d00d1e05`.
- Inventory: all 99 `tests/ops/**/test_*.py` files present in this checkout.
- Invocation: each file ran in a separate pytest process with `-q --tb=short --disable-warnings -m smoke`.
- The first artifact batch covers 19 unique files and `resume_results.json` covers the other 80. Five collector-side `DRIVER_ERROR` entries were rerun independently and are overridden by `driver_error_rerun_results.json` in the merged totals below.

## Environment verified for the five reruns

- Python 3.10.12; PyTorch 2.9.0; torch_musa 2.9.0+0680da1.
- TileLang 0.1.12+musa.2.gitc06332db loaded from `/host/zdl/tilelang_musa/tilelang/__init__.py`.
- TileOPs loaded from `/host/zdl/TileOPs/src/tileops/__init__.py`.
- MTT S5000, MP31 capability 3.1, 60 multiprocessors.
- The reruns used physical GPUs 1-5. `MUSA_VISIBLE_DEVICES` renumbered each selected GPU to process-local device 0.
- Every rerun had independent TileLang cache/temp, MATE workspace, and `TMPDIR`, plus a 600-second per-file timeout.

The two earlier batches did not embed their device binding and software versions in their machine-readable artifacts. They were produced from this dated workspace, but that provenance gap should be retained when interpreting the merged result.

## Merged result

| Result unit  | Passed | Failed | Skipped | Deselected | Error |
| ------------ | -----: | -----: | ------: | ---------: | ----: |
| Pytest cases |   1803 |    431 |     438 |       1114 |     1 |

| File status                          | Count |
| ------------------------------------ | ----: |
| Pass with at least one executed case |    37 |
| Pass with all selected cases skipped |     9 |
| Fail                                 |    52 |
| No smoke tests selected              |     1 |
| Total files                          |    99 |

No `DRIVER_ERROR` remains after the focused reruns. The remaining collection error is `tests/ops/test_moe_shared_fused_moe_distributed.py`; it is a real pytest collection error in the recorded smoke gate, not a driver-probe failure.

## Focused reruns

| File                                  | Result                              |
| ------------------------------------- | ----------------------------------- |
| `test_dropout.py`                     | 22 passed, 6 deselected             |
| `test_logical_reduce.py`              | 86 passed, 5 skipped, 34 deselected |
| `test_reduce.py`                      | 80 passed, 91 deselected            |
| `test_reduce_variance_conformance.py` | 171 passed                          |
| `test_vector_norm.py`                 | 94 passed, 16 deselected            |

## Evidence boundary

These counts are a repository-wide `smoke`-marker correctness/collection inventory on the Q3 branch, not the narrower Q3 50-op representative acceptance gate. They do not establish full-suite support, end-to-end model correctness, benchmark latency, throughput, or SOL. A passing file can contain deselected or skipped cases; a failing file can also contain passing cases.

Artifacts:

- `resume_results.json`: second-batch machine-readable results.
- `driver_error_rerun_results.json`: focused rerun metadata.
- The first-batch and per-file raw logs remain local run evidence and are not
  versioned; the aggregate counts above preserve their reviewed conclusion.
