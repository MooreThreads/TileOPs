"""Correct the 2026-11-07 published gate without changing measurements or history."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import os
import shutil
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
build_site = importlib.import_module("scripts.site").build_site
regression_page = importlib.import_module("scripts.site").regression_page
status_page = importlib.import_module("scripts.site").status_page

SITE = ROOT / "dist/site"
TARGET = SITE / "runs/2026-11-07"
POLICY = "Every comparable published case ratio must be strictly > 0.80."


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if (TARGET / "per_case_gate_audit.json").exists():
        raise FileExistsError("per-case gate audit already exists; refusing to overwrite it")
    record_path = TARGET / "operator_status.json"
    meta_path = TARGET / "meta.json"
    index_path = SITE / "index.html"
    paths = [record_path, meta_path, TARGET / "status.html", TARGET / "regression.html", index_path]
    before = {str(path): digest(path) for path in paths}
    record = json.loads(record_path.read_text())
    original = copy.deepcopy(record)
    if len(record["operators"]) != 206 or record["summary"]["ops_total"] != 206:
        raise ValueError("unexpected operator count")
    changes = []
    for operator in record["operators"]:
        bench = operator["benchmark"]
        if bench["status"] not in {"meets_80", "below_80"}:
            continue
        rows = [
            row
            for row in bench.get("rows", [])
            if row.get("state") == "passed" and row.get("ratio") is not None
        ]
        if len(rows) != bench.get("comparable_rows") or not rows:
            raise ValueError(f"{operator['op']}: inconsistent comparable row count")
        if any(
            not isinstance(row["ratio"], (int, float)) or not math.isfinite(row["ratio"])
            for row in rows
        ):
            raise ValueError(f"{operator['op']}: invalid ratio")
        failures = [
            {"name": row["name"], "ratio": row["ratio"]} for row in rows if row["ratio"] <= 0.8
        ]
        status = "below_80" if failures else "meets_80"
        if bench["status"] != status:
            changes.append(
                {
                    "op": operator["op"],
                    "previous": bench["status"],
                    "corrected": status,
                    "failing_cases": failures,
                }
            )
        bench["status"] = status
        bench["reason"] = (
            "one or more comparable ratios <=0.80" if failures else "every comparable ratio >0.80"
        )
        if bench.get("non_comparable_rows"):
            bench["reason"] += (
                f"; {bench['non_comparable_rows']} rows explicitly have no runnable reference"
            )
        if (
            operator["overall"] in {"supported", "correct_only"}
            and operator["correctness"]["status"] == "supported"
        ):
            operator["overall"] = "supported" if status == "meets_80" else "correct_only"
    for key, field in (("benchmark", "benchmark"), ("overall", "overall")):
        values = Counter(
            (op[field]["status"] if field == "benchmark" else op[field])
            for op in record["operators"]
        )
        record["summary"][key] = dict(sorted(values.items()))
    record["performance_gate"] = {
        "policy": POLICY,
        "basis": "published row ratios",
        "adaptation_completion_unchanged": True,
    }
    for old, new in zip(original["operators"], record["operators"], strict=False):
        assert old["benchmark"].get("rows") == new["benchmark"].get("rows")
        assert old["correctness"] == new["correctness"]
    meta = json.loads(meta_path.read_text())
    meta["summary"] = record["summary"]
    meta["performance_gate"] = record["performance_gate"]
    nav = '<p class="nav"><a href="../../index.html">&larr; All runs</a></p>'
    notice = "<p>Performance gate: every comparable published case ratio must be strictly &gt; 0.80. Earlier dates use the former gate; changes across policies are not performance regressions. Adaptation completion is separate.</p>"
    previous = json.loads((SITE / "runs/2026-11-06/operator_status.json").read_text())
    with tempfile.TemporaryDirectory(dir=SITE / ".publishing") as temporary:
        stage = Path(temporary)
        (stage / "runs").mkdir()
        for path in (SITE / "runs").glob("*/meta.json"):
            destination = stage / "runs" / path.parent.name
            destination.mkdir()
            shutil.copy2(path, destination / "meta.json")
        (stage / "runs/2026-11-07/meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        build_site._write_index(stage)
        index = (
            (stage / "index.html")
            .read_text()
            .replace(
                '<section class="panel"><h2>History</h2>',
                notice + '<section class="panel"><h2>History</h2>',
            )
        )
        outputs = {
            record_path: json.dumps(record, ensure_ascii=False, indent=2) + "\n",
            meta_path: json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
            TARGET / "status.html": status_page.render(record, nav + notice),
            TARGET / "regression.html": regression_page.render(record, previous, nav + notice),
            index_path: index,
        }
        for path in paths:
            if digest(path) != before[str(path)]:
                raise RuntimeError(f"publication changed concurrently: {path}")
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        backup = SITE / ".backups" / f"per-case-gate-{stamp}"
        backup.mkdir(parents=True)
        for path in paths:
            shutil.copy2(path, backup / ("index.html" if path == index_path else path.name))
        audit = {
            "policy": POLICY,
            "source_sha256": before[str(record_path)],
            "changes": changes,
            "summary_before": original["summary"],
            "summary_after": record["summary"],
            "backup": str(backup.relative_to(SITE)),
        }
        (TARGET / "per_case_gate_audit.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
        )
        for number, (path, contents) in enumerate(outputs.items()):
            candidate = stage / f"output-{number}"
            candidate.write_text(contents)
            os.replace(candidate, path)
    print(
        json.dumps(
            {
                "changed_operators": len(changes),
                "changed_cases": sum(len(item["failing_cases"]) for item in changes),
                "summary": record["summary"],
                "backup": str(backup),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
