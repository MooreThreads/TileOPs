# MUSA validation reports

> **Historical evidence.** For current MUSA support and benchmark results, use
> the [daily evaluation workflow](../../musa_dev/build_site/README.md). Everything in this directory is a
> dated snapshot from an earlier effort: keep it for provenance, and read its own
> snapshot note before using its counts.

This directory keeps the compact, reviewable outputs of the MUSA validation
runs: reproduction scripts, run manifests, aggregate JSON, and Markdown
summaries. Per-process pytest logs, JUnit XML, compiler dumps, cache files, and
other bulky raw evidence remain local and are ignored by Git.

## Current post-rebase snapshot

[`post_rebase_20260828/`](post_rebase_20260828/) is the all-operator snapshot
for branch `q3-musa-50op-profile-20260824` at
`c75c88d5c44534a3cfeeb8f985e432b2bb9a8f44`.

- Functional smoke mapping covers 178 manifest Ops and 2718 collected cases:
  106 Ops are fully supported, 39 partially pass, and 33 remain unsupported.
- The performance sweep completed all 178 Ops: 88 meet the operator gate, 19
  are below it, 66 failed their benchmark matrix, 3 are incomplete, and 2 have
  no comparable reference.
- Joining the two reports by Op name leaves 71 Ops that both pass the strict
  functional rule and meet the performance gate.
- The operator gate requires median reference/TileOPs device time `>= 0.80x`
  and every comparable workload `>= 0.60x`.
- The recorded full sweep disabled the optional `torch.compile` column because
  of the then-installed Triton metadata ABI. Eager torch remained the primary
  reference used by the gate.

The reproduction scripts under this snapshot are superseded by
`scripts/status/`; the JSON and Markdown summaries are kept as the historical
baseline.

`performance_invalid_missing_l2_property/` is retained as an explicitly
invalid pre-fix attempt. It stopped before full coverage because the MTT S5000
device properties did not expose an L2-size field. Do not use it for current
performance counts.

## Historical snapshots

- [`q3_acceptance_20260827/`](q3_acceptance_20260827/) is the pre-rebase,
  repository-wide smoke inventory at `c04a9856`. It is useful for failure
  provenance, but it is superseded by the case-aware post-rebase report.
- [`non_q3_perf_20260828/`](non_q3_perf_20260828/) is the earlier 119-Op
  non-Q3 sweep at `c04a9856`. Its `final_summary` adds correctness gating and an
  idle-GPU repeat, but it is not a single current all-Op snapshot.

Counts from different snapshots must not be added together. Use these reports
only for provenance or regression analysis.
