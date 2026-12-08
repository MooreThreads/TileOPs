#!/usr/bin/env python3
"""Parallel, resumable per-file MUSA smoke runner for post-rebase evidence."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "functionality"
TMP_ROOT = Path("/tmp/tileops_post_rebase_smoke_20260828")
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

spec = importlib.util.spec_from_file_location(
    "support_report", ROOT / "scripts" / "musa_ops_support_report.py"
)
support = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(support)

LOCK = threading.Lock()


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def source_fingerprint() -> tuple[str, str]:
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


def write_aggregate(results: list[dict], expected: int, head: str, fingerprint: str) -> None:
    results = sorted(results, key=lambda item: item["file"])
    counts = Counter(item["status"] for item in results)
    payload = {
        "updated_at": utc_now(),
        "git_head": head,
        "source_fingerprint": fingerprint,
        "expected_files": expected,
        "completed_files": len(results),
        "remaining_files": expected - len(results),
        "by_status": dict(sorted(counts.items())),
        "results": results,
    }
    (OUT / "progress.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # Canonical support reporter consumes this reuse payload shape.
    (OUT / "functional_smoke_results.json").write_text(
        json.dumps(
            {
                "run_id": "post_rebase_20260828",
                "marker": "smoke",
                "results": results,
                "support_rows": [],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def load_completed(head: str, fingerprint: str) -> dict[str, dict]:
    completed: dict[str, dict] = {}
    raw_dir = OUT / "raw"
    if not raw_dir.exists():
        return completed
    for path in raw_dir.glob("*.json"):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if item.get("git_head") == head and item.get("source_fingerprint") == fingerprint:
            completed[item["file"]] = item
    return completed


def run_one(
    test_file: Path,
    physical_device: int,
    timeout_s: int,
    head: str,
    fingerprint: str,
) -> dict:
    rel = test_file.relative_to(ROOT).as_posix()
    slug = rel.replace("/", "__")
    log_path = OUT / "logs" / f"{slug}.log"
    junit_path = OUT / "junit" / f"{slug}.xml"
    raw_path = OUT / "raw" / f"{slug}.json"
    attempt = str(int(time.time() * 1000))
    task_tmp = TMP_ROOT / f"gpu{physical_device}" / slug / attempt
    for name in ("tilelang_tmp", "mate", "tmp"):
        (task_tmp / name).mkdir(parents=True, exist_ok=True)
    cache_dir = TMP_ROOT / f"gpu{physical_device}" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "/usr/bin/python",
        "-u",
        "-m",
        "pytest",
        "-q",
        rel,
        "--tb=short",
        "--disable-warnings",
        "-p",
        "no:cacheprovider",
        "-m",
        "smoke",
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
            "TILELANG_TMP_DIR": str(task_tmp / "tilelang_tmp"),
            "MATE_WORKSPACE_BASE": str(task_tmp / "mate"),
            "TMPDIR": str(task_tmp / "tmp"),
        }
    )
    print(f"[{physical_device}] START {rel}", flush=True)
    start = time.monotonic()
    timed_out = False
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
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
            with log_path.open("a", encoding="utf-8") as log_append:
                log_append.write(f"\nTIMEOUT after {timeout_s}s\n")
    elapsed = time.monotonic() - start
    output = log_path.read_text(encoding="utf-8", errors="replace")
    counts = support._parse_counts(output)
    status = support._classify_result(rc, counts, timed_out)
    result = {
        "file": rel,
        "cmd": cmd,
        "status": status,
        "rc": rc,
        "seconds": round(elapsed, 3),
        "counts": counts,
        "log": log_path.relative_to(ROOT).as_posix(),
        "junit": junit_path.relative_to(ROOT).as_posix(),
        "physical_device": physical_device,
        "process_local_device": 0,
        "timed_out": timed_out,
        "git_head": head,
        "source_fingerprint": fingerprint,
    }
    tmp_path = raw_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(raw_path)
    print(
        f"[{physical_device}] DONE {rel}: {status} {counts} {elapsed:.1f}s",
        flush=True,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="1,2,3,4,5")
    parser.add_argument("--timeout-s", type=int, default=900)
    args = parser.parse_args()
    devices = [int(value) for value in args.devices.split(",") if value.strip()]
    files = support._discover_test_files(ROOT)
    head, fingerprint = source_fingerprint()

    for name in ("logs", "junit", "raw"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    completed = load_completed(head, fingerprint)
    write_aggregate(list(completed.values()), len(files), head, fingerprint)
    pending = [path for path in files if path.relative_to(ROOT).as_posix() not in completed]
    shards: list[list[Path]] = [[] for _ in devices]
    for index, path in enumerate(pending):
        shards[index % len(devices)].append(path)

    def run_shard(device: int, shard: list[Path]) -> None:
        for path in shard:
            item = run_one(path, device, args.timeout_s, head, fingerprint)
            with LOCK:
                completed[item["file"]] = item
                write_aggregate(list(completed.values()), len(files), head, fingerprint)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [
            pool.submit(run_shard, device, shard)
            for device, shard in zip(devices, shards, strict=False)
        ]
        for future in futures:
            future.result()
    write_aggregate(list(completed.values()), len(files), head, fingerprint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
