#!/usr/bin/env python3
"""Build strict Op support rows from isolated per-file pytest collection."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
FUNC = HERE / "functionality"
COLLECT = HERE / "collect_cases_one.py"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

spec = importlib.util.spec_from_file_location(
    "support_report", ROOT / "scripts" / "musa_ops_support_report.py"
)
support = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(support)


def collect_one(relpath: str, device: int, timeout_s: int) -> tuple[str, list[dict], dict | None]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
            "TILEOPS_BACKEND": "musa",
            "TILEOPS_TARGET": "musa",
            "MUSA_VISIBLE_DEVICES": str(device),
        }
    )
    cmd = [
        "/usr/bin/python",
        "-u",
        str(COLLECT),
        "--root",
        str(ROOT),
        "--file",
        relpath,
        "--marker",
        "smoke",
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        return relpath, [], {"file": relpath, "kind": "timeout", "output": output[-4000:]}
    marker = "__TILEOPS_CASES_JSON__"
    payload_line = next(
        (line for line in reversed(proc.stdout.splitlines()) if line.startswith(marker)), None
    )
    log_path = FUNC / "collection_logs" / f"{relpath.replace('/', '__')}.log"
    log_path.write_text(proc.stdout, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or payload_line is None:
        return (
            relpath,
            [],
            {
                "file": relpath,
                "kind": "process_error",
                "returncode": proc.returncode,
                "log": log_path.relative_to(ROOT).as_posix(),
            },
        )
    payload = json.loads(payload_line[len(marker) :])
    return relpath, payload["cases"], None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", default="1,2,3,4,5")
    parser.add_argument("--timeout-s", type=int, default=180)
    args = parser.parse_args()
    devices = [int(value) for value in args.devices.split(",") if value.strip()]
    (FUNC / "collection_logs").mkdir(parents=True, exist_ok=True)

    payload = json.loads((FUNC / "functional_smoke_results.json").read_text())
    results = payload["results"]
    files = [item["file"] for item in results]
    cases: list[dict] = []
    errors: list[dict] = []

    def task(index_file: tuple[int, str]):
        index, relpath = index_file
        return collect_one(relpath, devices[index % len(devices)], args.timeout_s)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        for relpath, file_cases, error in pool.map(task, enumerate(files)):
            print(
                f"COLLECT {relpath}: cases={len(file_cases)} error={None if error is None else error['kind']}",
                flush=True,
            )
            cases.extend(file_cases)
            if error is not None:
                errors.append(error)

    manifest = support.load_manifest()
    rows = support._build_case_support_rows(
        manifest=manifest,
        results=results,
        cases=cases,
        root=ROOT,
    )
    by_support = Counter(row["musa_support"] for row in rows)
    report = {
        "run_id": "post_rebase_20260828",
        "marker": "smoke",
        "manifest_ops": len(manifest),
        "test_files": len(results),
        "collected_cases": len(cases),
        "collection_errors": errors,
        "by_support": dict(sorted(by_support.items())),
        "support_rows": rows,
    }
    (FUNC / "functional_support_case_aware.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Post-rebase MUSA functional support",
        "",
        "- Scope: all manifest Ops and `tests/ops/**/test_*.py -m smoke`.",
        "- Strict rule: an Op is supported only when every selected mapped smoke case comes from a PASS file and at least one case passed.",
        f"- Manifest Ops: `{len(manifest)}`",
        f"- Collected smoke cases: `{len(cases)}`",
        f"- Collection-isolated files with errors: `{len(errors)}`",
    ]
    for key, value in sorted(by_support.items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "| Family | Op | Support | Selected | Passed | Failed | Skipped | Unknown | Evidence |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in rows:
        lines.append(
            f"| `{row['family']}` | `{row['op']}` | `{row['musa_support']}` | "
            f"{row['cases_total']} | {row['passed']} | {row['failed']} | "
            f"{row['skipped']} | {row['unknown']} | {row['evidence']} |"
        )
    (FUNC / "functional_support_case_aware.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
