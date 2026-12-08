# TileLang MUSA Skills

Codex skills for developing, debugging, profiling, optimizing, and validating
TileLang kernels on MUSA, plus the repository-level operator status sweeps.

## Layout

- `skills/tilelang-musa/` - suite entry point and shared MUSA references.
- `skills/tilelang/` - task-specific TileLang MUSA skills, organized like `tilelang-cuda-skills`.
- `skills/tilelang-musa-topk/` - DeepSeek V4 topk512-specific skill.
- `skills/tileops-musa-status/` - run the full correctness/smoke and benchmark sweeps and refresh `docs/status/operator_status.json`.

## Current Skills

- `$tilelang-musa` - general entry point and reference router.
- `$writing-tilelang-musa-kernels` - author new TileLang MUSA kernels.
- `$debugging-tilelang-musa-programs` - debug compile/runtime/correctness failures.
- `$profiling-tilelang-musa-programs` - benchmark and profile TileLang MUSA kernels.
- `$optimizing-tilelang-musa-programs` - tune correct TileLang MUSA kernels.
- `$testing-tilelang-musa-fwd-bwd-kernels` - validate forward/backward/autograd kernels.
- `$tilelang-musa-topk` - DeepSeek V4 topk512-specific workflow.
- `$tileops-musa-status` - tally MUSA operator support and benchmark data across the whole manifest.

## Install/Sync

To install these skills into Codex discovery, copy individual skill folders to `~/.codex/skills/`. For the task-specific skills under `skills/tilelang/`, copy each child folder, not the parent `tilelang` directory.

```bash
cp -a skills/tilelang/* ~/.codex/skills/
cp -a skills/tilelang-musa ~/.codex/skills/
cp -a skills/tilelang-musa-topk ~/.codex/skills/
cp -a skills/tileops-musa-status ~/.codex/skills/
```

## TODO References

Some references intentionally contain TODO placeholders so they can be filled with MUSA-tested material later, especially generated-code audit, Moore Perf usage, autotuning, kernel templates, and fwd/bwd gradient testing.
