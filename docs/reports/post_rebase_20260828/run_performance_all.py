#!/usr/bin/env python3
"""Fresh-cache performance runner for every implemented manifest Op."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "performance"
TMP_ROOT = Path("/tmp/tileops_post_rebase_perf_valid_20260830")
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from tileops.manifest import load_manifest  # noqa: E402

LOCK = threading.Lock()
MANUAL_FUNCTIONS = {
    "DeltaNetFwdOp": ["test_deltanet_vs_fla_fwd"],
    "DeltaNetBwdOp": ["test_deltanet_vs_fla_bwd"],
    "GatedDeltaNetBHTDFwdOp": ["test_gated_deltanet_bhtd_vs_fla_fwd"],
    "GatedDeltaNetBwdOp": ["test_gated_deltanet_vs_fla_bwd"],
    "GLAFwdOp": ["test_gla_fwd_bench"],
    "GLABwdOp": ["test_gla_bwd_bench"],
    "GroupNormFwdOp": ["test_group_norm_bench", "test_group_norm_no_affine_bench"],
    "FusedMoeFwdOp": ["test_fused_moe_fwd_bench"],
}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def source_identity() -> tuple[str, str]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    digest = hashlib.sha256()
    digest.update(subprocess.check_output(["git", "diff", "--binary"], cwd=ROOT))
    for relpath in (
        "benchmarks/skip_reasons.py",
        "benchmarks/tests/test_musa_benchmark_skip_reasons.py",
    ):
        path = ROOT / relpath
        if path.exists():
            digest.update(relpath.encode())
            digest.update(path.read_bytes())
    return head, digest.hexdigest()


def resolve_functions(
    manifest: dict[str, dict], target_ops: set[str]
) -> dict[str, tuple[str, list[str]]]:
    all_names = set(manifest)
    ops_by_file: dict[str, set[str]] = defaultdict(set)
    for op_name in target_ops:
        bench = (manifest[op_name].get("source") or {}).get("bench") or ""
        if not bench:
            raise RuntimeError(f"{op_name}: source.bench missing")
        ops_by_file[bench].add(op_name)
    found_by_op: dict[str, list[str]] = defaultdict(list)
    for relpath, file_ops in sorted(ops_by_file.items()):
        tree = ast.parse((ROOT / relpath).read_text(encoding="utf-8"), filename=relpath)
        constants: dict[str, set[str]] = {}
        changed = True
        while changed:
            changed = False
            for node in tree.body:
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                value = node.value
                values: set[str] = set()
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    values.add(value.value)
                elif isinstance(value, (ast.List, ast.Tuple, ast.Set)):
                    for item in value.elts:
                        if isinstance(item, ast.Constant) and isinstance(item.value, str):
                            values.add(item.value)
                        elif isinstance(item, ast.Name):
                            values.update(constants.get(item.id, set()))
                elif isinstance(value, ast.Name):
                    values.update(constants.get(value.id, set()))
                values &= all_names
                for target in targets:
                    if (
                        isinstance(target, ast.Name)
                        and values
                        and constants.get(target.id) != values
                    ):
                        constants[target.id] = set(values)
                        changed = True
        for fn in tree.body:
            if not isinstance(
                fn, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) or not fn.name.startswith("test_"):
                continue
            found: set[str] = set()
            for node in ast.walk(fn):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if node.value in all_names:
                        found.add(node.value)
                elif isinstance(node, ast.Name):
                    if node.id in all_names:
                        found.add(node.id)
                    found.update(constants.get(node.id, set()))
                elif isinstance(node, ast.Attribute) and node.attr in all_names:
                    found.add(node.attr)
            for op_name in found & file_ops:
                found_by_op[op_name].append(fn.name)

    mappings: dict[str, tuple[str, list[str]]] = {}
    for op_name in sorted(target_ops):
        relpath = str((manifest[op_name].get("source") or {})["bench"])
        functions = MANUAL_FUNCTIONS.get(op_name, sorted(set(found_by_op.get(op_name, []))))
        if not functions:
            raise RuntimeError(f"{op_name}: benchmark test function not resolved")
        if op_name not in MANUAL_FUNCTIONS and len(functions) != 1:
            raise RuntimeError(f"{op_name}: ambiguous functions {functions}")
        mappings[op_name] = (relpath, functions)
    return mappings


def properties(case: ET.Element) -> dict[str, str]:
    return {
        prop.attrib["name"]: prop.attrib.get("value", "")
        for prop in case.findall("./properties/property")
    }


def parse_junit(path: Path, target_op: str) -> tuple[list[dict], dict[str, int]]:
    if not path.exists():
        return [], {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    rows = []
    counts = Counter()
    for case in ET.parse(path).getroot().iter("testcase"):
        if case.find("error") is not None:
            state = "error"
        elif case.find("failure") is not None:
            state = "failed"
        elif case.find("skipped") is not None:
            state = "skipped"
        else:
            state = "passed"
        counts[state] += 1
        props = properties(case)
        ratio = props.get("baseline_ratio")
        row = {
            "name": case.attrib.get("name", ""),
            "state": state,
            "reported_op": props.get("op"),
            "ratio": float(ratio) if ratio else None,
            "tileops_device_busy_ms": props.get("tileops_device_busy_ms"),
            "baseline_device_busy_ms": props.get("baseline_device_busy_ms"),
            "baseline_tag": props.get("baseline_tag"),
            "timing": props.get("tileops_timing"),
            "p10_ms": props.get("tileops_device_busy_p10_ms"),
            "p90_ms": props.get("tileops_device_busy_p90_ms"),
            "n_samples": props.get("tileops_n_samples"),
            "dtype": props.get("tileops_dtype"),
        }
        if state == "passed" and row["reported_op"] not in (None, target_op):
            row["op_mismatch"] = True
        rows.append(row)
    return rows, {key: counts.get(key, 0) for key in ("passed", "failed", "skipped", "error")}


def classify(rc: int, timed_out: bool, rows: list[dict], counts: dict[str, int]) -> dict:
    ratios = [row["ratio"] for row in rows if row["state"] == "passed" and row["ratio"]]
    timings = sorted({row["timing"] for row in rows if row.get("timing")})
    mismatches = sum(bool(row.get("op_mismatch")) for row in rows)
    result = {
        "comparable_rows": len(ratios),
        "median_ratio": statistics.median(ratios) if ratios else None,
        "min_ratio": min(ratios) if ratios else None,
        "max_ratio": max(ratios) if ratios else None,
        "timing_methods": timings,
        "op_mismatches": mismatches,
    }
    if timed_out:
        status, reason = "timeout", "per-Op timeout"
    elif rc != 0 or counts["failed"] or counts["error"]:
        status, reason = "failed", "pytest benchmark failed"
    elif counts["skipped"]:
        status, reason = "incomplete", "one or more benchmark rows skipped"
    elif mismatches:
        status, reason = "failed", "reported Op mismatch"
    elif not ratios:
        status, reason = "no_comparable_reference", "no baseline ratio recorded"
    elif len(ratios) != counts["passed"]:
        status, reason = "incomplete", "one or more passed rows lack a baseline"
    elif statistics.median(ratios) >= 0.80 and min(ratios) >= 0.60:
        status, reason = "meets_80", "median >=0.80 and every row >=0.60"
    else:
        status, reason = "below_80", "median <0.80 or one row <0.60"
    result.update({"status": status, "reason": reason})
    return result


def write_summary(expected_ops: list[str]) -> None:
    results = []
    for op_name in expected_ops:
        path = OUT / "raw" / op_name / "result.json"
        if path.exists():
            results.append(json.loads(path.read_text(encoding="utf-8")))
    by_status = Counter(item["classification"]["status"] for item in results)
    payload = {
        "updated_at": utc_now(),
        "expected_ops": len(expected_ops),
        "completed_ops": len(results),
        "remaining_ops": len(expected_ops) - len(results),
        "by_status": dict(sorted(by_status.items())),
        "results": sorted(results, key=lambda item: item["op"]),
    }
    (OUT / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Post-rebase all-Op performance",
        "",
        f"- Expected: `{payload['expected_ops']}`",
        f"- Completed: `{payload['completed_ops']}`",
        f"- Remaining: `{payload['remaining_ops']}`",
    ]
    for key, value in sorted(by_status.items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "| Op | Device | Status | Rows | Median | Min |",
            "| --- | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for item in payload["results"]:
        cls = item["classification"]
        median, low = cls["median_ratio"], cls["min_ratio"]
        lines.append(
            f"| `{item['op']}` | {item['physical_device']} | `{cls['status']}` | "
            f"{cls['comparable_rows']} | {'—' if median is None else f'{median:.3f}x'} | "
            f"{'—' if low is None else f'{low:.3f}x'} |"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_one(
    op_name: str,
    bench_file: str,
    functions: list[str],
    device: int,
    timeout_s: int,
    head: str,
    fingerprint: str,
) -> dict:
    out_dir = OUT / "raw" / op_name
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "result.json"
    if result_path.exists():
        old = json.loads(result_path.read_text(encoding="utf-8"))
        if old.get("git_head") == head and old.get("source_fingerprint") == fingerprint:
            print(f"[{device}] SKIP {op_name}: {old['classification']['status']}", flush=True)
            return old
    stamp = str(int(time.time() * 1000))
    task_tmp = TMP_ROOT / f"gpu{device}" / op_name / stamp
    for name in ("tilelang_tmp", "mate", "tmp"):
        (task_tmp / name).mkdir(parents=True, exist_ok=True)
    cache = TMP_ROOT / f"gpu{device}" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    junit = out_dir / "junit.xml"
    log_path = out_dir / "pytest.log"
    profile = out_dir / "profile_run.log"
    profile.unlink(missing_ok=True)
    cmd = ["/usr/bin/python", "-u", "-m", "pytest", "-q"]
    cmd.extend(f"{ROOT / bench_file}::{function}" for function in functions)
    cmd.extend([f"--rootdir={ROOT}", "--tb=short", "-p", "no:cacheprovider", f"--junitxml={junit}"])
    env = os.environ.copy()
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
            "TILEOPS_BACKEND": "musa",
            "TILEOPS_TARGET": "musa",
            "MUSA_VISIBLE_DEVICES": str(device),
            "TILEOPS_DISABLE_TORCH_COMPILE_BASELINE": "1",
            "TILELANG_CACHE_DIR": str(cache),
            "TILELANG_TMP_DIR": str(task_tmp / "tilelang_tmp"),
            "MATE_WORKSPACE_BASE": str(task_tmp / "mate"),
            "TMPDIR": str(task_tmp / "tmp"),
        }
    )
    print(f"[{device}] START {op_name}", flush=True)
    started = utc_now()
    start = time.monotonic()
    timed_out = False
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=out_dir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                rc = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                rc = proc.wait()
    elapsed = time.monotonic() - start
    rows, counts = parse_junit(junit, op_name)
    classification = classify(rc, timed_out, rows, counts)
    result = {
        "op": op_name,
        "git_head": head,
        "source_fingerprint": fingerprint,
        "bench_file": bench_file,
        "test_functions": functions,
        "physical_device": device,
        "process_local_device": 0,
        "started_at": started,
        "finished_at": utc_now(),
        "elapsed_seconds": round(elapsed, 3),
        "timeout_seconds": timeout_s,
        "timed_out": timed_out,
        "returncode": rc,
        "counts": counts,
        "rows": rows,
        "classification": classification,
        "artifacts": {
            "pytest_log": log_path.relative_to(OUT).as_posix(),
            "junit": junit.relative_to(OUT).as_posix(),
            "profile": profile.relative_to(OUT).as_posix() if profile.exists() else None,
        },
    }
    tmp_result = result_path.with_suffix(".json.tmp")
    tmp_result.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_result.replace(result_path)
    print(
        f"[{device}] DONE {op_name}: {classification['status']} "
        f"median={classification['median_ratio']} rows={classification['comparable_rows']} "
        f"{elapsed:.1f}s",
        flush=True,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="1,2,3,4")
    parser.add_argument("--timeout-s", type=int, default=1800)
    args = parser.parse_args()
    devices = [int(value) for value in args.devices.split(",") if value.strip()]
    manifest = load_manifest()
    target_ops = {name for name, entry in manifest.items() if entry.get("status") == "implemented"}
    mappings = resolve_functions(manifest, target_ops)
    head, fingerprint = source_identity()
    expected = sorted(target_ops)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run_manifest.json").write_text(
        json.dumps(
            {
                "created_at": utc_now(),
                "git_head": head,
                "source_fingerprint": fingerprint,
                "target_ops": expected,
                "devices": devices,
                "timeout_seconds_per_op": args.timeout_s,
                "torch_compile_baseline": {
                    "enabled": False,
                    "reason": "torch 2.9.0 expects Triton binary metadata.cluster_dims, which installed triton_musa 3.5 omits; eager torch remains the reference",
                },
                "mappings": {
                    op: {"bench_file": mappings[op][0], "test_functions": mappings[op][1]}
                    for op in expected
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_summary(expected)
    shards = [[] for _ in devices]
    for index, op_name in enumerate(expected):
        shards[index % len(devices)].append(op_name)

    def shard(device: int, ops: list[str]) -> None:
        for op_name in ops:
            bench_file, functions = mappings[op_name]
            run_one(op_name, bench_file, functions, device, args.timeout_s, head, fingerprint)
            with LOCK:
                write_summary(expected)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [
            pool.submit(shard, device, ops) for device, ops in zip(devices, shards, strict=False)
        ]
        for future in futures:
            future.result()
    write_summary(expected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
