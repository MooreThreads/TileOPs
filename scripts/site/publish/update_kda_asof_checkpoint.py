"""Single read-only live-checkpoint snapshot; existing pages only, not polling."""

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
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("/workspace/TileOPs")
sys.path.insert(0, str(ROOT))
build_site = importlib.import_module("scripts.site").build_site
status_page = importlib.import_module("scripts.site").status_page

SITE = ROOT / "dist/site"
DATE = "2026-11-01"
LIVE = SITE / "runs" / DATE
OP = "KDAFwdOp"
SRC = Path("/workspace/TileOPs-linear-attention/.cache/linear-kda-uniform-bench-gpu7-20261101")
checkpoint = SRC / "benchmark/raw" / OP / "checkpoint.jsonl"
native = Path(
    "/workspace/TileOPs-linear-attention/src/tileops/musa/kernels/linear_attention/kda_prefill.py"
)
native_sha = hashlib.sha256(native.read_bytes()).hexdigest()
assert native_sha == "636183c46ff8069219c1626ee02ac16b4a09516a44501c0200de36e749198537"
assert native_sha in (SRC / "runner.log").read_text()
asof = datetime.now(UTC).isoformat()
stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
allbytes = checkpoint.read_bytes()
data = allbytes[: allbytes.rfind(b"\n") + 1]
groups = {}
for line_number, line in enumerate(data.splitlines(), 1):
    e = json.loads(line)
    if e.get("event") == "report":
        groups.setdefault((e["nodeid"], e.get("worker_pid")), {})[e["when"]] = (
            e,
            line_number,
            hashlib.sha256(line).hexdigest(),
        )
expected_map = json.loads(
    Path("/workspace/TileOPs-linear-attention/docs/status/op_cases.json").read_text()
)["ops"][OP]["bench"]
expected = {f + "::" + n for f, nodes in expected_map.items() for n in nodes}
assert len(expected) == 57
valid = []
failed = []
for (node, pid), phases in groups.items():
    if any(v[0]["outcome"] == "failed" for v in phases.values()):
        failed.append(node)
    if not all(
        k in phases and phases[k][0]["outcome"] == "passed" for k in ["setup", "call", "teardown"]
    ):
        continue
    call, line, line_sha = phases["call"]
    props = dict(call["user_properties"])
    assert node in expected
    if props.get("op") != OP or props.get("tileops_timing") != "mupti":
        continue
    ms = float(props.get("tileops_device_busy_ms", 0))
    assert math.isfinite(ms) and ms > 0
    valid.append((node, pid, phases, props))
assert not failed and 14 < len(valid) < 57
assert len({v[0] for v in valid}) == len(valid)
record = json.loads((LIVE / "operator_status.json").read_text())
completion = json.loads((LIVE / "completion_44.json").read_text())
assert completion["completed"] == 38
before = copy.deepcopy(record)
centry = next(e for e in completion["operators"] if e["op"] == OP)
assert not centry["completed"]
oldentry = next(e for e in record["operators"] if e["op"] == OP)
oldcase = {r["name"] for r in oldentry["benchmark"]["rows"]}
assert oldcase <= {v[0].split("::")[-1] for v in valid}
STAGE = SITE / ".publishing" / ("KDA-asof-" + stamp) / DATE
shutil.copytree(LIVE, STAGE)
BACKUP = SITE / ".backups" / ("KDA-asof-" + stamp)
BACKUP.mkdir(parents=True)
shutil.copy2(SITE / "index.html", BACKUP / "index.html")
rel = Path("evidence/kda-asof-checkpoint-20261101") / stamp
(STAGE / rel).mkdir(parents=True, exist_ok=True)
(STAGE / rel / "checkpoint.jsonl").write_bytes(data)
for source, name in [
    (native, "kda_prefill.py"),
    (SRC / "runner.log", "runner_source_log_snapshot.log"),
]:
    shutil.copy2(source, STAGE / rel / name)
snapshot = {
    "original_live_path": str(checkpoint),
    "snapshot_url": str(rel / "checkpoint.jsonl"),
    "snapshot_bytes": len(data),
    "snapshot_sha256": hashlib.sha256(data).hexdigest(),
    "as_of_utc": asof,
    "last_event_timestamp": json.loads(data.splitlines()[-1]).get("timestamp"),
    "discarded_incomplete_tail_bytes": len(allbytes) - len(data),
    "not_live_polling": True,
}


def num(props, key):
    v = props.get(key)
    if v is None:
        return None
    value = float(v)
    assert math.isfinite(value)
    return value


rows = []
proofs = []
for node, pid, phases, props in valid:
    call, line, line_sha = phases["call"]
    origin = {
        "kind": "formal_original_case_actual_checkpoint_snapshot",
        "snapshot": snapshot,
        "worker_pid": pid,
        "source_nodeid": node,
        "sourceRowSHA256": hashlib.sha256(
            json.dumps(call, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "original_call_line_SHA256": line_sha,
        "original_call_line": line,
        "completed_phases": {
            phase: {
                "outcome": phases[phase][0]["outcome"],
                "timestamp": phases[phase][0]["timestamp"],
                "source_line": phases[phase][1],
                "original_line_SHA256": phases[phase][2],
            }
            for phase in ["setup", "call", "teardown"]
        },
    }
    rows.append(
        {
            "name": node.split("::")[-1],
            "state": "passed",
            "reported_op": OP,
            "ratio": num(props, "baseline_ratio"),
            "tileops_device_busy_ms": num(props, "tileops_device_busy_ms"),
            "baseline_device_busy_ms": num(props, "baseline_device_busy_ms"),
            "baseline_tag": props.get("baseline_tag"),
            "baseline_status": props.get("baseline_status"),
            "baseline_reason": props.get("baseline_reason"),
            "timing": props["tileops_timing"],
            "dtype": props.get("tileops_dtype"),
            "tflops": num(props, "tileops_tflops"),
            "flops": num(props, "tileops_flops"),
            "bytes": num(props, "tileops_bytes"),
            "roof_key": props.get("tileops_roof_key"),
            "uncounted_copy_ms": num(props, "tileops_uncounted_copy_ms"),
            "alternatives": {},
            "inputs": json.loads(props["tileops_inputs"]) if props.get("tileops_inputs") else {},
            "evidence_origin": origin,
        }
    )
    proofs.append({"nodeid": node, "properties": props, "origin": origin})
n = len(rows)
pending = 57 - n
reason = (
    f"{n}/57 verified,{pending} pending (as-of {asof}; fixed checkpoint snapshot, not realtime)"
)
report = {
    "artifact_kind": "verified_partial_formal_checkpoint_asof_snapshot",
    "op": OP,
    "as_of_utc": asof,
    "status": "incomplete",
    "reason": reason,
    "completed": False,
    "verified_cases": n,
    "expected_cases": 57,
    "pending_cases": sorted(expected - {v[0] for v in valid}),
    "failed_cases": failed,
    "rows": rows,
    "case_evidence": proofs,
    "source_snapshot": snapshot,
    "source_pairing_scope": {
        "native_sha256": native_sha,
        "runner_start_source_matches_current": True,
        "owner_candidate_correctness": "Owner reported full46 numerical candidate on the same unchanged source; not automatically promoted or synthesized as a new formal full pair",
        "final57_and_final_correctness_pairing_pending": True,
    },
    "no_fake_JUnit": True,
    "not_fake_single_invocation_times": True,
    "snapshot_only_no_polling": True,
}
(STAGE / rel / "partial_report.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n"
)
prior = STAGE / rel / "prior_operator_snapshot.json"
prior.write_text(json.dumps(oldentry, ensure_ascii=False, indent=2) + "\n")
oldentry["benchmark"].update(
    status="incomplete",
    reason=reason,
    rows=rows,
    comparable_rows=sum(r["ratio"] is not None for r in rows),
    partial_report={
        "url": str(rel / "partial_report.json"),
        "verified": n,
        "expected": 57,
        "pending": pending,
        "as_of_utc": asof,
        "not_terminal": True,
        "no_live_polling": True,
    },
)
centry.update(
    completed=False,
    status="incomplete",
    reason=reason,
    benchmark_status="incomplete",
    benchmark_counts={"passed": n, "failed": 0, "skipped": 0, "error": 0, "pending": pending},
    benchmark_rows=n,
    partial_benchmark_report={
        "url": str(rel / "partial_report.json"),
        "verified_cases": n,
        "expected_cases": 57,
        "pending": pending,
        "as_of_utc": asof,
        "not_realtime": True,
    },
)
for name in [
    "checkpoint.jsonl",
    "kda_prefill.py",
    "runner_source_log_snapshot.log",
    "partial_report.json",
    "prior_operator_snapshot.json",
]:
    p = STAGE / rel / name
    centry["raw_checksums_and_urls"]["KDA-asof/" + stamp + "/" + name] = {
        "url": str(rel / name),
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
    }
(STAGE / "operator_status.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
(STAGE / "completion_44.json").write_text(
    json.dumps(completion, ensure_ascii=False, indent=2) + "\n"
)
p = STAGE / "status.html"
old = p.read_text()
nav = re.search(r'<div class="controls">(.*?)<button class="theme"', old, re.S).group(1)
nav += (
    "<p>KDA "
    + str(n)
    + "/57 verified，"
    + str(pending)
    + " pending；as-of "
    + asof
    + " 固定快照，非实时，不计完成。</p>"
)
p.write_text(status_page.render(record, nav=nav))
p = STAGE / "completion_44.html"
text = p.read_text()
start = text.index('<tr id="' + OP + '">')
end = text.find("<tr id=", start + 1)
assert end != -1
detail = (
    "<details><summary>"
    + str(n)
    + " formal verified rows (as-of snapshot)</summary><table><tr><th>case</th><th>native ms</th><th>ratio</th><th>sourceRowSHA</th></tr>"
    + "".join(
        "<tr><td>"
        + r["name"]
        + "</td><td>"
        + str(r["tileops_device_busy_ms"])
        + "</td><td>"
        + str(r["ratio"])
        + "</td><td>"
        + r["evidence_origin"]["sourceRowSHA256"]
        + "</td></tr>"
        for r in rows
    )
    + "</table></details>"
)
replacement = (
    '<tr id="'
    + OP
    + '"><td>linear_attention</td><td>'
    + OP
    + "</td><td>incomplete</td><td>候选source一致，最终配对待完成</td><td>"
    + str(n)
    + "/57 verified</td><td>"
    + reason
    + '<br><a href="'
    + str(rel / "partial_report.json")
    + '">真实as-of partial报告/原始bytes与逐row SHA</a>'
    + detail
    + "</td></tr>"
)
text = text[:start] + replacement + text[end:]
p.write_text(text)
visible = sum(len(e["benchmark"]["rows"]) for e in record["operators"])
assert visible == 1786 + 17 + n
other = {e["op"]: e for e in before["operators"]}
assert all(e == other[e["op"]] for e in record["operators"] if e["op"] != OP)
by = {e["op"]: e for e in record["operators"]}
for op, h in json.loads(
    Path("/tmp/site-quant-records-readonly-checksums-20261101.json").read_text()
).items():
    assert (
        hashlib.sha256(json.dumps(by[op], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        == h
    )
p = STAGE / "meta.json"
m = json.loads(p.read_text())
m.setdefault("incomplete_operator_partial_evidence", {})[OP] = {
    "verified": n,
    "expected": 57,
    "pending": pending,
    "as_of_utc": asof,
    "completed": False,
}
p.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n")
p = STAGE / "publication_audit.json"
a = json.loads(p.read_text())
a["backup"] = str(BACKUP)
a["KDA_asof_partial_update"] = {
    "as_of_utc": asof,
    "verified": n,
    "expected": 57,
    "pending": pending,
    "strict_count": 38,
    "visible_rows": visible,
    "source_bytes_SHA": snapshot["snapshot_sha256"],
    "every_row_three_phases_and_positive_MUPTI": True,
    "current_native_matches_runner_start": native_sha,
    "other205_operator_records_unchanged": True,
    "no_GPU_jobs_started_or_interrupted": True,
}
a.pop("http_verification", None)
p.write_text(json.dumps(a, ensure_ascii=False, indent=2) + "\n")
libc = ctypes.CDLL(None, use_errno=True)
f = libc.renameat2
f.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
assert f(-100, os.fsencode(STAGE), -100, os.fsencode(LIVE), 2) == 0
STAGE.rename(BACKUP / DATE)
build_site._write_index(SITE)
p = SITE / "index.html"
text = p.read_text().replace(
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p>',
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p><section class="panel"><h2>严格完成38/44</h2><p>206ops；'
    + str(visible)
    + "条可见明细（含FusedShared17条partial＋KDA"
    + str(n)
    + "条partial，均不计完成）。KDA "
    + str(n)
    + "/57，"
    + str(pending)
    + " pending；as-of "
    + asof
    + ' 固定快照，非实时。<a href="runs/'
    + DATE
    + '/status.html">既有明细</a></p></section>',
)
fd, tmp = tempfile.mkstemp(prefix=".index-KDA-asof-", dir=SITE)
with os.fdopen(fd, "w") as out:
    out.write(text)
os.replace(tmp, p)
print(
    json.dumps(
        {
            "strict_completed": 38,
            "operators": 206,
            "visible_rows": visible,
            "KDA_verified": n,
            "KDA_pending": pending,
            "as_of_utc": asof,
            "checkpoint_SHA": snapshot["snapshot_sha256"],
            "snapshot_url": str(rel / "partial_report.json"),
        },
        ensure_ascii=False,
    )
)
