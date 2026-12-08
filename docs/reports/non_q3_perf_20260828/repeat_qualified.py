#!/usr/bin/env python3
"""Sequential idle-GPU repeat of the correctness-qualified performance candidates."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("non_q3_runner", HERE / "run_non_q3_perf.py")
runner = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(runner)

runner.OUTPUT = HERE / "repeat_idle_gpu1"
runner.OUTPUT.mkdir(parents=True, exist_ok=True)

final = json.loads((HERE / "final_summary.json").read_text(encoding="utf-8"))
ops = final["fresh_non_q3_qualified_ops"]
manifest = runner.load_manifest()
mappings = runner.resolve_test_functions(manifest, set(ops))
head = runner.git_output("rev-parse", "HEAD")

for op_name in ops:
    bench_file, test_function = mappings[op_name]
    runner.run_one(
        op_name,
        bench_file,
        test_function,
        physical_device=1,
        timeout_s=1800,
        head=head,
        resume=False,
    )
    runner.write_summary(ops)

runner.write_summary(ops)
