"""Publish verified partial formal checkpoint evidence, never a forged completed run/JUnit."""

import copy
import ctypes
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("/workspace/TileOPs")
sys.path.insert(0, str(ROOT))
build_site = importlib.import_module("scripts.site").build_site
status_page = importlib.import_module("scripts.site").status_page

SITE = ROOT / "dist/site"
LIVE = SITE / "runs/2026-11-01"
OP = "KDAFwdOp"
SCOPE = Path("/tmp/kda-verified-partial14-20261101.json")
coverage = json.loads(SCOPE.read_text())
assert len(coverage["cases"]) == 14
record = json.loads((LIVE / "operator_status.json").read_text())
completion = json.loads((LIVE / "completion_44.json").read_text())
assert completion["completed"] == 38
entry = next(o for o in completion["operators"] if o["op"] == OP)
assert not entry["completed"]
before = copy.deepcopy(record)
by = {o["op"]: o for o in record["operators"]}
expected_map = json.loads(
    Path("/workspace/TileOPs-linear-attention/docs/status/op_cases.json").read_text()
)["ops"][OP]["bench"]
expected = {n for f, nodes in expected_map.items() for n in nodes}
assert len(expected) == 57
stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
STAGE = SITE / ".publishing" / ("partialKDA14-" + stamp) / "2026-11-01"
shutil.copytree(LIVE, STAGE)
BACKUP = SITE / ".backups" / ("partialKDA14-" + stamp)
BACKUP.mkdir(parents=True)
shutil.copy2(SITE / "index.html", BACKUP / "index.html")
rel = Path("evidence/kda-verified-partial14-20261101")
(STAGE / rel).mkdir(parents=True, exist_ok=True)
# Immutable snapshots of exactly the complete JSONL lines read; current files may keep growing.
snapshots = {}
events_by_source = {}
for number, path in enumerate(sorted({v["raw_path"] for v in coverage["cases"].values()})):
    source = Path(path)
    data = source.read_bytes()
    complete = data[: data.rfind(b"\n") + 1]
    assert complete
    target = STAGE / rel / f"checkpoint-snapshot-{number}.jsonl"
    target.write_bytes(complete)
    snapshots[path] = {
        "snapshot_url": str(rel / target.name),
        "snapshot_sha256": hashlib.sha256(complete).hexdigest(),
        "snapshot_bytes": len(complete),
        "original_live_source": path,
        "live_source_full_SHA_not_claimed_stable": True,
    }
    items = []
    for line_number, line in enumerate(complete.splitlines(), 1):
        event = json.loads(line)
        items.append((event, line_number, hashlib.sha256(line).hexdigest()))
    events_by_source[path] = items
    entry["raw_checksums_and_urls"]["partial-formal-checkpoint/" + target.name] = {
        "url": str(rel / target.name),
        "sha256": snapshots[path]["snapshot_sha256"],
    }


def number(props, key):
    value = props.get(key)
    if value is None:
        return None
    result = float(value)
    assert math.isfinite(result)
    return result


rows = []
verified = []
for nodeid, prior in sorted(coverage["cases"].items()):
    assert nodeid in expected
    candidates = [
        (e, line, h)
        for e, line, h in events_by_source[prior["raw_path"]]
        if e.get("nodeid", "").split("::")[-1] == nodeid and e.get("event") == "report"
    ]
    groups = {}
    for e, line, h in candidates:
        groups.setdefault(e.get("worker_pid"), {})[e["when"]] = (e, line, h)
    matches = [
        (pid, phases)
        for pid, phases in groups.items()
        if all(
            ph in phases and phases[ph][0]["outcome"] == "passed"
            for ph in ["setup", "call", "teardown"]
        )
    ]
    assert len(matches) == 1, nodeid
    pid, phases = matches[0]
    call, line, linehash = phases["call"]
    props = dict(call["user_properties"])
    assert props["op"] == OP and props.get("tileops_timing") == "mupti"
    ms = number(props, "tileops_device_busy_ms")
    assert ms > 0 and ms == prior["tileops_device_busy_ms"]
    assert prior["worker_pid"] == pid
    origin = {
        "kind": "actual_formal_checkpoint_completed_case",
        "original_live_checkpoint": prior["raw_path"],
        "immutable_snapshot": snapshots[prior["raw_path"]],
        "worker_pid": pid,
        "call_source_line_number": line,
        "sourceRowSHA256": hashlib.sha256(
            json.dumps(call, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest(),
        "original_call_JSONL_line_SHA256": linehash,
        "completed_phases": {
            ph: {
                "outcome": phases[ph][0]["outcome"],
                "timestamp": phases[ph][0]["timestamp"],
                "source_line": phases[ph][1],
                "original_JSONL_line_SHA256": phases[ph][2],
            }
            for ph in ["setup", "call", "teardown"]
        },
        "not_a_completed_operator_run": True,
    }
    inputs = json.loads(props["tileops_inputs"]) if props.get("tileops_inputs") else {}
    row = {
        "name": nodeid.split("::")[-1],
        "state": "passed",
        "reported_op": OP,
        "ratio": number(props, "baseline_ratio"),
        "tileops_device_busy_ms": ms,
        "baseline_device_busy_ms": number(props, "baseline_device_busy_ms"),
        "baseline_tag": props.get("baseline_tag"),
        "baseline_status": props.get("baseline_status"),
        "baseline_reason": props.get("baseline_reason"),
        "timing": props["tileops_timing"],
        "dtype": props.get("tileops_dtype"),
        "tflops": number(props, "tileops_tflops"),
        "flops": number(props, "tileops_flops"),
        "bytes": number(props, "tileops_bytes"),
        "roof_key": props.get("tileops_roof_key"),
        "uncounted_copy_ms": number(props, "tileops_uncounted_copy_ms"),
        "alternatives": {},
        "inputs": inputs,
        "evidence_origin": origin,
    }
    rows.append(row)
    verified.append({"nodeid": nodeid, "timing": ms, "properties": props, "source": origin})
assert len(rows) == 14
pending = sorted(expected - set(coverage["cases"]))
assert len(pending) == 43
partial = {
    "artifact_kind": "verified_partial_formal_checkpoint_report",
    "op": OP,
    "status": "incomplete",
    "reason": "14/57 verified,43 pending",
    "completed": False,
    "operator_run_terminal": False,
    "verified_cases": 14,
    "expected_cases": 57,
    "pending_cases": pending,
    "failed_verified_cases": 0,
    "rows": rows,
    "verified_case_proof": verified,
    "source_snapshots": snapshots,
    "scope_source": {
        "original_main_coverage_report": str(SCOPE),
        "report_sha256": hashlib.sha256(SCOPE.read_bytes()).hexdigest(),
        "owner_verification": "Main agent supplied native SHA/frozen candidate scope and formal runner path; auditor independently verified all14 exact setup/call/teardown events and original MUPTI properties. Not candidate diagnostic rows.",
        "manifest_function": expected_map,
        "source_pairing_status": "Formal KDA runner source SHA636183 matches current native and owner-confirmed candidate46-pass source; final57-case benchmark and complete correctness pairing remain pending. This14-case snapshot is not a full completed run.",
    },
    "no_JUnit_fabricated": True,
    "old_failed_raw_history_retained": True,
    "no_NCR_invented_from_missing_ratio": True,
    "not_a_fake_single_17case_process_run": True,
    "aggregate_started_at": None,
    "aggregate_finished_at": None,
    "aggregate_elapsed_seconds": None,
}
report = STAGE / rel / "partial_report.json"
report.write_text(json.dumps(partial, ensure_ascii=False, indent=2) + "\n")
entry["raw_checksums_and_urls"]["partial-formal-checkpoint/partial_report.json"] = {
    "url": str(rel / "partial_report.json"),
    "sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
}
source = STAGE / rel / "main_verified_coverage_snapshot.json"
shutil.copy2(SCOPE, source)
entry["raw_checksums_and_urls"][
    "partial-formal-checkpoint/main_verified_coverage_snapshot.json"
] = {"url": str(rel / source.name), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
prior = STAGE / rel / "prior_current_operator_status.json"
prior.write_text(json.dumps(by[OP], ensure_ascii=False, indent=2) + "\n")
b = by[OP]["benchmark"]
b.update(
    status="incomplete",
    reason="14/57 verified,43 pending",
    rows=rows,
    comparable_rows=sum(r["ratio"] is not None for r in rows),
    median_ratio=None,
    min_ratio=None,
    max_ratio=None,
    timing_methods=["mupti"],
    elapsed_seconds=None,
    baselines=sorted({r["baseline_tag"] for r in rows if r.get("baseline_tag")}),
    partial_report={
        "url": str(rel / "partial_report.json"),
        "verified": 14,
        "expected": 57,
        "pending": 43,
        "not_terminal": True,
        "source_pairing_status": "formal source-scope verified; final full-pair pending",
    },
)
entry["completed"] = False
entry["status"] = "incomplete"
entry["reason"] = "14/57 verified,43 pending"
entry["benchmark_status"] = "incomplete"
entry["benchmark_counts"] = {"passed": 14, "failed": 0, "skipped": 0, "error": 0, "pending": 43}
entry["benchmark_rows"] = 14
entry["partial_benchmark_report"] = {
    "url": str(rel / "partial_report.json"),
    "verified_cases": 14,
    "expected_cases": 57,
    "remaining_cases": pending,
    "completion_not_claimed": True,
}
by[OP]["overall"] = "correct_only"
record["summary"]["benchmark"] = dict(
    sorted(Counter(o["benchmark"]["status"] for o in record["operators"]).items())
)
record["summary"]["overall"] = dict(
    sorted(Counter(o["overall"] for o in record["operators"]).items())
)
assert completion["completed"] == 38 and sum(e["completed"] for e in completion["operators"]) == 38
(STAGE / "operator_status.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
(STAGE / "completion_44.json").write_text(
    json.dumps(completion, ensure_ascii=False, indent=2) + "\n"
)
# Existing pages only; original detailHtml already renders these genuine rows.
p = STAGE / "status.html"
old = p.read_text()
nav = re.search(r'<div class="controls">(.*?)<button class="theme"', old, re.S).group(1)
extra = re.search(r"<section><h2>逐case显式NCR.*?</section>", old, re.S)
rendered = status_page.render(record, nav=nav)
if extra:
    rendered = rendered.replace("</body>", extra.group(0) + "</body>")
p.write_text(rendered)
p = STAGE / "completion_44.html"
page = p.read_text()
start = page.index('<tr id="' + OP + '">')
end = page.find("<tr id=", start + 1)
end = len(page) if end == -1 else end
segment = page[start:end]
segment = segment.replace("no benchmark result", "14/57 verified,43 pending")
segment = segment.replace(
    "missing completed formal benchmark raw",
    "14/57 verified,43 pending; formal partial evidence only, complete-run pairing pending",
)
note = (
    '<p><a href="'
    + str(rel / "partial_report.json")
    + '">14/23已核验正式partial报告：逐case时间、sourceRowSHA与三阶段原始事件；6项仍pending，completion=false，不伪造JUnit。</a></p>'
)
segment = segment.replace("</td></tr>", note + "</td></tr>", 1)
page = page[:start] + segment + page[end:]
p.write_text(page)
p = STAGE / "meta.json"
m = json.loads(p.read_text())
m["summary"] = record["summary"]
m["incomplete_operator_partial_evidence"] = {
    OP: {"verified": 14, "expected": 57, "pending": 43, "completion": False}
}
p.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n")
# Protect every unrelated operator, original base and quant records.
oldby = {o["op"]: o for o in before["operators"]}
assert all(o == oldby[o["op"]] for o in record["operators"] if o["op"] != OP)
assert (
    len(record["operators"]) == 206
    and sum(len(o["benchmark"]["rows"]) for o in record["operators"]) == 1817
)
for op, h in json.loads(
    Path("/tmp/site-quant-records-readonly-checksums-20261101.json").read_text()
).items():
    assert (
        hashlib.sha256(json.dumps(by[op], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        == h
    )
p = STAGE / "publication_audit.json"
audit = json.loads(p.read_text())
audit["backup"] = str(BACKUP)
audit["verified_partial_publication"] = {
    "operator": OP,
    "verified_cases": 14,
    "expected_cases": 57,
    "pending": 43,
    "completed": False,
    "strict_count_unchanged": 38,
    "benchmark_rows_including_verified_partial": 1803,
    "source_rows_have_exact_phases_and_SHA": True,
    "original_checkpoint_snapshots_immutable": True,
    "JUnit_fabricated": False,
    "other205_operator_records_unchanged": True,
    "quant9_checksum_unchanged": True,
}
audit.pop("http_verification", None)
p.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
libc = ctypes.CDLL(None, use_errno=True)
f = libc.renameat2
f.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
assert f(-100, os.fsencode(STAGE), -100, os.fsencode(LIVE), 2) == 0
STAGE.rename(BACKUP / "2026-11-01")
build_site._write_index(SITE)
p = SITE / "index.html"
page = p.read_text()
banner = '<section class="panel"><h2>严格完成38/44</h2><p>206 operators；1817条可见benchmark明细，其中17条为KDA正式partial（14/57 verified,43 pending），不计该op完成。<a href="runs/2026-11-01/status.html">既有逐case明细页</a></p></section>'
page = page.replace(
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p>',
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p>' + banner,
)
fd, tmp = tempfile.mkstemp(prefix=".index-partialKDA14-", dir=SITE)
with os.fdopen(fd, "w") as out:
    out.write(page)
os.replace(tmp, p)
print("PARTIAL17_PUBLISHED;strict38/206;visible1817incl17partial;completedFalse;other205unchanged")
