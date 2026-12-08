#!/usr/bin/env python3
"""Run the 119 implemented non-Q3 manifest benchmarks with isolated processes."""

from __future__ import annotations

import argparse
import ast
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
OUTPUT = Path(__file__).resolve().parent
TMP_ROOT = Path("/tmp/tileops_non_q3_perf_20260828")
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.Q3.q3_profile_report import Q3_REPORT_OPS  # noqa: E402

from tileops.manifest import load_manifest  # noqa: E402

WRITE_LOCK = threading.Lock()


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def git_output(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True, stderr=subprocess.STDOUT
    ).strip()


def resolve_test_functions(
    manifest: dict[str, dict], target_ops: set[str]
) -> dict[str, tuple[str, str]]:
    """Resolve one benchmark test function per op from manifest and AST evidence."""
    all_names = set(manifest)
    ops_by_file: dict[str, set[str]] = defaultdict(set)
    for name in target_ops:
        bench = (manifest[name].get("source") or {}).get("bench") or ""
        if not bench:
            raise RuntimeError(f"{name}: manifest has no source.bench")
        ops_by_file[bench].add(name)

    resolved: dict[str, tuple[str, str]] = {}
    for relpath, file_ops in sorted(ops_by_file.items()):
        path = ROOT / relpath
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=relpath)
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
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not fn.name.startswith("test_"):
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
            found &= file_ops
            for op_name in found:
                if op_name in resolved:
                    raise RuntimeError(
                        f"{op_name}: multiple benchmark functions: {resolved[op_name]} and "
                        f"{(relpath, fn.name)}"
                    )
                if len(found) != 1:
                    raise RuntimeError(
                        f"{relpath}::{fn.name}: ambiguous target ops {sorted(found)}"
                    )
                resolved[op_name] = (relpath, fn.name)

    missing = sorted(target_ops - set(resolved))
    if missing:
        raise RuntimeError(f"missing benchmark function mapping: {missing}")
    return resolved


def testcase_properties(case: ET.Element) -> dict[str, str]:
    return {
        prop.attrib["name"]: prop.attrib.get("value", "")
        for prop in case.findall("./properties/property")
    }


def parse_junit(path: Path, target_op: str) -> tuple[list[dict], dict[str, int]]:
    if not path.exists():
        return [], {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    root = ET.parse(path).getroot()
    rows: list[dict] = []
    counts = Counter()
    for case in root.iter("testcase"):
        if case.find("error") is not None:
            state = "error"
        elif case.find("failure") is not None:
            state = "failed"
        elif case.find("skipped") is not None:
            state = "skipped"
        else:
            state = "passed"
        counts[state] += 1
        props = testcase_properties(case)
        ratio = props.get("baseline_ratio")
        row = {
            "name": case.attrib.get("name", ""),
            "state": state,
            "reported_op": props.get("op"),
            "tileops_device_busy_ms": props.get("tileops_device_busy_ms"),
            "baseline_tag": props.get("baseline_tag"),
            "baseline_device_busy_ms": props.get("baseline_device_busy_ms"),
            "ratio": float(ratio) if ratio else None,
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


def classify(returncode: int, timed_out: bool, rows: list[dict], counts: dict[str, int]) -> dict:
    ratios = [row["ratio"] for row in rows if row["state"] == "passed" and row["ratio"]]
    timings = sorted({row["timing"] for row in rows if row.get("timing")})
    op_mismatches = sum(bool(row.get("op_mismatch")) for row in rows)
    summary = {
        "comparable_rows": len(ratios),
        "median_ratio": statistics.median(ratios) if ratios else None,
        "min_ratio": min(ratios) if ratios else None,
        "max_ratio": max(ratios) if ratios else None,
        "timing_methods": timings,
        "op_mismatches": op_mismatches,
    }
    if timed_out:
        status = "timeout"
        reason = "per-op timeout"
    elif returncode != 0 or counts["failed"] or counts["error"]:
        status = "failed"
        reason = "pytest benchmark failed"
    elif counts["skipped"]:
        status = "incomplete"
        reason = "one or more manifest benchmark rows skipped"
    elif op_mismatches:
        status = "failed"
        reason = "benchmark report op does not match target op"
    elif not ratios:
        status = "no_comparable_reference"
        reason = "no baseline ratio recorded"
    elif len(ratios) != counts["passed"]:
        status = "incomplete"
        reason = "one or more passed benchmark rows have no comparable baseline"
    elif summary["median_ratio"] >= 0.80 and summary["min_ratio"] >= 0.60:
        status = "meets_80"
        reason = "median ratio >=0.80 and no representative row <0.60"
    else:
        status = "below_80"
        reason = "median ratio <0.80 or a representative row <0.60"
    summary.update({"status": status, "reason": reason})
    return summary


def write_summary(expected_ops: list[str]) -> None:
    results = []
    for op_name in expected_ops:
        path = OUTPUT / "raw" / op_name / "result.json"
        if path.exists():
            results.append(json.loads(path.read_text(encoding="utf-8")))
    by_status = Counter(item["classification"]["status"] for item in results)
    payload = {
        "updated_at": utc_now(),
        "expected_ops": len(expected_ops),
        "completed_ops": len(results),
        "remaining_ops": len(expected_ops) - len(results),
        "by_status": dict(sorted(by_status.items())),
        "results": results,
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Non-Q3 implemented Op performance rerun",
        "",
        f"Updated: `{payload['updated_at']}`",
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
            "| Op | Device | Status | Rows | Median | Range |",
            "| --- | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for item in sorted(results, key=lambda value: value["op"]):
        cls = item["classification"]
        median = cls["median_ratio"]
        low, high = cls["min_ratio"], cls["max_ratio"]
        lines.append(
            f"| `{item['op']}` | {item['physical_device']} | `{cls['status']}` | "
            f"{cls['comparable_rows']} | "
            f"{'—' if median is None else f'{median:.3f}x'} | "
            f"{'—' if low is None else f'{low:.3f}–{high:.3f}x'} |"
        )
    (OUTPUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_one(
    op_name: str,
    bench_file: str,
    test_function: str,
    physical_device: int,
    timeout_s: int,
    head: str,
    resume: bool,
) -> dict:
    out_dir = OUTPUT / "raw" / op_name
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "result.json"
    if resume and result_path.exists():
        old = json.loads(result_path.read_text(encoding="utf-8"))
        if old.get("git_head") == head:
            print(
                f"[{physical_device}] SKIP {op_name}: {old['classification']['status']}", flush=True
            )
            return old

    attempt = str(int(time.time()))
    tmp_dir = TMP_ROOT / f"gpu{physical_device}" / op_name / attempt
    for name in ("tilelang_tmp", "mate", "tmp"):
        (tmp_dir / name).mkdir(parents=True, exist_ok=True)
    cache_dir = TMP_ROOT / f"gpu{physical_device}" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    junit_path = out_dir / "junit.xml"
    log_path = out_dir / "pytest.log"
    profile_path = out_dir / "profile_run.log"
    profile_path.unlink(missing_ok=True)
    cmd = [
        "/usr/bin/python",
        "-u",
        "-m",
        "pytest",
        "-q",
        f"{ROOT / bench_file}::{test_function}",
        f"--rootdir={ROOT}",
        "--tb=short",
        f"--junitxml={junit_path}",
    ]
    env = os.environ.copy()
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
            "TILEOPS_BACKEND": "musa",
            "TILEOPS_TARGET": "musa",
            "MUSA_VISIBLE_DEVICES": str(physical_device),
            "TILELANG_CACHE_DIR": str(cache_dir),
            "TILELANG_TMP_DIR": str(tmp_dir / "tilelang_tmp"),
            "MATE_WORKSPACE_BASE": str(tmp_dir / "mate"),
            "TMPDIR": str(tmp_dir / "tmp"),
        }
    )
    print(f"[{physical_device}] START {op_name} {bench_file}::{test_function}", flush=True)
    started_at = utc_now()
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
            returncode = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                returncode = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                returncode = proc.wait()
    elapsed = time.monotonic() - start
    generated_profile = out_dir / "profile_run.log"
    if generated_profile.exists() and generated_profile != profile_path:
        generated_profile.replace(profile_path)
    rows, counts = parse_junit(junit_path, op_name)
    classification = classify(returncode, timed_out, rows, counts)
    result = {
        "op": op_name,
        "git_head": head,
        "bench_file": bench_file,
        "test_function": test_function,
        "physical_device": physical_device,
        "process_local_device": 0,
        "started_at": started_at,
        "finished_at": utc_now(),
        "elapsed_seconds": round(elapsed, 3),
        "timeout_seconds": timeout_s,
        "timed_out": timed_out,
        "returncode": returncode,
        "command": cmd,
        "cache_dir": str(cache_dir),
        "tmp_dir": str(tmp_dir),
        "counts": counts,
        "rows": rows,
        "classification": classification,
        "artifacts": {
            "pytest_log": str(log_path.relative_to(OUTPUT)),
            "junit": str(junit_path.relative_to(OUTPUT)),
            "profile": str(profile_path.relative_to(OUTPUT)) if profile_path.exists() else None,
        },
    }
    result_tmp = result_path.with_suffix(".json.tmp")
    result_tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    result_tmp.replace(result_path)
    print(
        f"[{physical_device}] DONE {op_name}: {classification['status']} "
        f"median={classification['median_ratio']} rows={classification['comparable_rows']} "
        f"elapsed={elapsed:.1f}s",
        flush=True,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="1,2,3,4")
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    devices = [int(value) for value in args.devices.split(",") if value.strip()]
    if not devices:
        raise SystemExit("--devices must not be empty")
    manifest = load_manifest()
    implemented = {name for name, entry in manifest.items() if entry.get("status") == "implemented"}
    target_ops = implemented - set(Q3_REPORT_OPS)
    if len(target_ops) != 119:
        raise RuntimeError(
            f"expected 119 implemented non-Q3 ops, found {len(target_ops)}; source scope drifted"
        )
    if args.only:
        unknown = sorted(set(args.only) - target_ops)
        if unknown:
            raise RuntimeError(f"--only contains non-target ops: {unknown}")
        target_ops = set(args.only)
    mappings = resolve_test_functions(manifest, target_ops)
    head = git_output("rev-parse", "HEAD")
    expected_ops = sorted(target_ops)
    metadata = {
        "created_at": utc_now(),
        "git_branch": git_output("branch", "--show-current"),
        "git_head": head,
        "manifest_total": len(manifest),
        "implemented_total": len(implemented),
        "excluded_q3_ops": len(Q3_REPORT_OPS),
        "target_ops": expected_ops,
        "devices": devices,
        "timeout_seconds_per_op": args.timeout_s,
        "classification": {
            "meets_80": "median reference/tileops >=0.80 and minimum row >=0.60",
            "below_80": "median <0.80 or minimum row <0.60",
            "no_comparable_reference": "no baseline ratio recorded",
            "incomplete": "one or more benchmark rows skipped",
            "failed": "pytest/benchmark/report failure",
            "timeout": "per-op hard timeout",
        },
        "timing": "repository benchmark harness; expected MUSA event timing with symmetric candidate/reference ordering",
        "mappings": {
            op: {"bench_file": mappings[op][0], "test_function": mappings[op][1]}
            for op in expected_ops
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "run_manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_summary(expected_ops)

    shards: list[list[str]] = [[] for _ in devices]
    for index, op_name in enumerate(expected_ops):
        shards[index % len(devices)].append(op_name)

    def run_shard(device: int, ops: list[str]) -> None:
        for op_name in ops:
            bench_file, test_function = mappings[op_name]
            run_one(
                op_name,
                bench_file,
                test_function,
                device,
                args.timeout_s,
                head,
                not args.no_resume,
            )
            with WRITE_LOCK:
                write_summary(expected_ops)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [
            pool.submit(run_shard, device, shard)
            for device, shard in zip(devices, shards, strict=True)
        ]
        for future in futures:
            future.result()
    write_summary(expected_ops)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
