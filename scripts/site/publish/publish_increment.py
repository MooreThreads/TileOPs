"""Offline, single-operator publication; retains every other published operator unchanged."""

import argparse
import copy
import hashlib
import importlib
import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("/workspace/TileOPs")
sys.path.insert(0, str(ROOT))
parse_profile_log = importlib.import_module("scripts.profile_report").parse_profile_log
build_site = importlib.import_module("scripts.site").build_site
status_page = importlib.import_module("scripts.site").status_page

p = argparse.ArgumentParser()
p.add_argument("--op", required=True)
p.add_argument("--correctness-run", type=Path, required=True)
p.add_argument("--benchmark-run", type=Path, required=True)
p.add_argument("--date", required=True)
p.add_argument("--replace", action="store_true")
p.add_argument("--site-root", type=Path)
p.add_argument("--evidence-only", action="store_true")
a = p.parse_args()
op = a.op
site = a.site_root or ROOT / "dist/site"
target = site / "runs" / a.date
now = datetime.now(UTC).isoformat()
stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def read(p):
    return json.loads(p.read_text())


def dump(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


cp = a.correctness_run / "correctness/raw/ops" / f"{op}.json"
bp = a.benchmark_run / "benchmark/raw" / op / "result.json"
c, b = read(cp), read(bp)
assert c["status"] == "PASS" and c["returncode"] == 0 and not c["timed_out"]
assert c["counts"]["passed"] > 0 and not any(c["counts"][k] for k in ["failed", "error", "unknown"])
assert any(
    x.get("outcome") == "passed" and op in x.get("executed", []) and not x.get("torch_musa")
    for x in c["cases"]
)
assert (
    b["returncode"] == 0
    and not b["timed_out"]
    and b["classification"]["status"] in ["meets_80", "below_80", "no_comparable_reference"]
)
assert b["counts"]["passed"] > 0 and not any(b["counts"][k] for k in ["failed", "error", "skipped"])
assert c["git_head"] == b["git_head"]
assert len(b["rows"]) == b["counts"]["passed"]
cj = ET.parse(a.correctness_run / "correctness/junit" / f"{op}.xml")
assert not cj.findall(".//failure") and not cj.findall(".//error")
bj = ET.parse(a.benchmark_run / "benchmark/raw" / op / "junit.xml")
cases = bj.findall(".//testcase")
assert (
    len(cases) == len(b["rows"])
    and not bj.findall(".//failure")
    and not bj.findall(".//error")
    and not bj.findall(".//skipped")
)
props = {
    v.get("name"): {k.get("name"): k.get("value") for k in v.findall(".//property")} for v in cases
}
for r in b["rows"]:
    assert (
        r["state"] == "passed"
        and r["reported_op"] == op
        and r.get("timing") == "mupti"
        and r["tileops_device_busy_ms"] > 0
    )
    assert (
        props[r["name"]]["op"] == op
        and abs(float(props[r["name"]]["tileops_device_busy_ms"]) - r["tileops_device_busy_ms"])
        < 1e-8
    )
    if r.get("ratio") is not None:
        assert abs(float(props[r["name"]]["baseline_ratio"]) - r["ratio"]) < 1e-8
profile = a.benchmark_run / "benchmark/raw" / op / "profile_run.log"
assert len(
    [r for r in parse_profile_log(profile).rows if r.op == op and r.tag.startswith("tileops")]
) == len(b["rows"])
old = read(target / "operator_status.json")
completion = read(target / "completion_44.json")
assert len(old["operators"]) == 206 and len(completion["operators"]) == 44
entry = next(e for e in completion["operators"] if e["op"] == op)
was_complete = entry["completed"]
assert not was_complete or a.replace, "Already completed: replacement needs --replace"
previous_count = completion["completed"]
previous_rows = sum(len(e["benchmark"]["rows"]) for e in old["operators"])
backup = site / ".backups" / stamp
backup.mkdir(parents=True)
shutil.copy2(site / "index.html", backup / "index.html")
stage = site / ".publishing" / stamp / a.date
shutil.copytree(target, stage)
proofs = {}
for root, files in [
    (
        a.correctness_run,
        [
            Path("correctness/raw/ops") / f"{op}.json",
            Path("correctness/raw/ops") / f"{op}.cases.json",
            Path("correctness/junit") / f"{op}.xml",
            Path("correctness/logs") / f"{op}.log",
            Path("correctness/summary.json"),
        ],
    ),
    (
        a.benchmark_run,
        [
            Path("benchmark/raw") / op / "result.json",
            Path("benchmark/raw") / op / "junit.xml",
            Path("benchmark/raw") / op / "profile_run.log",
            Path("benchmark/logs") / f"{op}.log",
            Path("benchmark/summary.json"),
        ],
    ),
]:
    for f in files:
        source = root / f
        if source.exists():
            relative = Path("evidence") / root.name / f
            dst = stage / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dst)
            proofs[str(f)] = {"url": str(relative), "sha256": sha(source)}
record = copy.deepcopy(old)
operator = next(e for e in record["operators"] if e["op"] == op)
# Archive any earlier record of this operator before replacing its primary evidence.
dump(stage / "evidence/prior-published" / f"{op}-{stamp}.json", copy.deepcopy(operator))
operator["correctness"] = {
    "status": "supported",
    "supported": True,
    "cases_total": sum(c["counts"].values()),
    **c["counts"],
    "elapsed_seconds": c["seconds"],
    "evidence": str(c["counts"]),
}
operator["benchmark"] = {
    **copy.deepcopy(b["classification"]),
    "elapsed_seconds": b["elapsed_seconds"],
    "baselines": sorted(
        {r.get("baseline_tag", "") for r in b["rows"] if r.get("ratio") is not None}
    ),
    "rows": copy.deepcopy(b["rows"]),
}
operator["overall"] = "supported" if b["classification"]["status"] == "meets_80" else "correct_only"
oldops = {e["op"]: e for e in old["operators"]}
assert all(e == oldops[e["op"]] for e in record["operators"] if e["op"] != op)
base = read(site / "runs/2026-10-30/operator_status.json")
ops = {e["op"]: e for e in record["operators"]}
for e in base["operators"]:
    assert {r["name"] for r in e["benchmark"]["rows"]} <= {
        r["name"] for r in ops[e["op"]]["benchmark"]["rows"]
    }
record["generated_at"] = now
record["source"].setdefault("publication", {}).setdefault("increments", []).append(
    {
        "op": op,
        "correctness_run": str(a.correctness_run),
        "benchmark_run": str(a.benchmark_run),
        "published_at": now,
    }
)
for key in ["correctness", "benchmark", "overall"]:
    record["summary"][key] = dict(
        sorted(
            Counter(
                e[key]["status"] if key != "overall" else e[key] for e in record["operators"]
            ).items()
        )
    )
dump(stage / "operator_status.json", record)
entry.update(
    completed=True,
    run_id=a.benchmark_run.name,
    correctness_run_id=a.correctness_run.name,
    benchmark_run_id=a.benchmark_run.name,
    reason="paired formal correctness and benchmark completed",
    correctness_status=c["status"],
    correctness_counts=c["counts"],
    benchmark_status=b["classification"]["status"],
    benchmark_counts=b["counts"],
    benchmark_rows=len(b["rows"]),
    median_ratio=b["classification"]["median_ratio"],
    raw_checksums_and_urls=proofs,
    code_provenance={
        "correctness_git_head": c["git_head"],
        "benchmark_git_head": b["git_head"],
        "correctness_fingerprint": c["source_fingerprint"],
        "benchmark_fingerprint": b["source_fingerprint"],
    },
)
completion["completed"] += int(not was_complete and not a.evidence_only)
completion["published_at"] = now
completion["by_family"][entry["family"]]["completed"] += int(
    not was_complete and not a.evidence_only
)
entry.pop("current_native_status", None)
if a.evidence_only:
    entry.update(
        completed=False,
        status="source_pairing_pending",
        validation_status="source_pairing_pending",
        reason="Latest correctness and benchmark completed; same-implementation source/compiled-artifact pairing remains under review. Earlier failure retained only as history.",
    )
else:
    entry.pop("status", None)
    entry.pop("validation_status", None)
completion["policy_validation_pending"] = [
    e["op"]
    for e in completion["operators"]
    if not e["completed"] and e.get("status") == "policy_validation_pending"
]
completion["baseline_validation_pending"] = [
    e["op"]
    for e in completion["operators"]
    if not e["completed"] and e.get("status") == "baseline_validation_pending"
]
dump(stage / "completion_44.json", completion)
# Rebuild every qualification/header from the new canonical snapshot; never patch old banners.
subprocess.run(
    [sys.executable, str(Path(__file__).with_name("rebuild_completion_page.py")), str(stage)],
    check=True,
    timeout=30,
)
# Extend the profile without changing the previous operator sections.
oldprofile = (stage / "profile_run.log").read_text()
newprofile = profile.read_text()
start = newprofile.index("## " + op + "\n")
if "## " + op + "\n" in oldprofile:
    oldprofile, n = re.subn(
        r"^## " + re.escape(op) + r"\n.*?(?=^## |\Z)",
        lambda _: newprofile[start:].rstrip() + "\n\n",
        oldprofile,
        flags=re.M | re.S,
    )
    assert n == 1
else:
    assert "## " + op + "\n" not in oldprofile
    oldprofile = oldprofile.rstrip() + "\n\n" + newprofile[start:].rstrip() + "\n"
(stage / "profile_run.log").write_text(oldprofile)
nav = (
    '<p><a href="../../index.html">首页</a> · <a href="completion_44.html"><b>三类严格配对完成 '
    + str(completion["completed"])
    + '/44</b></a> · <a href="quant_history.html">quant 历史明细（不计44）</a> · <a href="publication_audit.json">发布核验</a></p>'
)
(stage / "status.html").write_text(status_page.render(record, nav=nav))
for cmd in [
    [
        sys.executable,
        str(ROOT / "scripts/profile_report.py"),
        str(stage / "profile_run.log"),
        "--output",
        str(stage / "perf.html"),
        "--png",
        str(stage / "perf.png"),
        "--nav",
        nav,
        "--profile",
        str(ROOT / "src/tileops/perf/profiles/mthreads/S5000.yaml"),
    ],
    [
        sys.executable,
        str(ROOT / "scripts/site/regression_page.py"),
        "--now",
        str(stage / "operator_status.json"),
        "--prev",
        str(site / "runs/2026-10-30/operator_status.json"),
        "--output",
        str(stage / "regression.html"),
        "--nav",
        nav,
    ],
]:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
meta = read(stage / "meta.json")
meta.update(summary=record["summary"], built_at=now, generated_at=now, source=record["source"])
meta["completion_44"] = {
    "completed": completion["completed"],
    "total": 44,
    "by_family": completion["by_family"],
}
dump(stage / "meta.json", meta)
audit = read(stage / "publication_audit.json")
dump(stage / "publication_audit.previous.json", audit)
audit.update(
    published_at=now,
    completed_44=completion["completed"],
    by_family=completion["by_family"],
    published_benchmark_rows=sum(len(e["benchmark"]["rows"]) for e in record["operators"]),
    last_increment={
        "op": op,
        "correctness_counts": c["counts"],
        "benchmark_counts": b["counts"],
        "status": b["classification"],
        "proofs": proofs,
        "previous_completion": previous_count,
        "previous_benchmark_rows": previous_rows,
        "only_this_operator_record_changed": True,
    },
    backup=str(backup),
)
audit.pop("http_verification", None)
dump(stage / "publication_audit.json", audit)
target.rename(backup / ("replaced-" + a.date))
stage.rename(target)
build_site._write_index(site)
index = site / "index.html"
text = index.read_text()
family = completion["by_family"]
count = completion["completed"]
benchrows = sum(e["benchmark_rows"] for e in completion["operators"] if e["completed"])
banner = (
    '<section class="panel"><h2>三类严格配对完成 '
    + str(count)
    + "/44</h2><p>MoE "
    + str(family["moe"]["completed"])
    + "/12 · linear attention "
    + str(family["linear_attention"]["completed"])
    + "/10 · attention "
    + str(family["attention"]["completed"])
    + '/22；不含 quantization。<a href="runs/'
    + a.date
    + '/completion_44.html">44项证据及'
    + str(benchrows)
    + "条完成benchmark明细</a></p></section>"
)
text = text.replace(
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p>',
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p>' + banner,
)
index.write_text(text)
print(
    json.dumps(
        {
            "completed": count,
            "total": 44,
            "operators": 206,
            "benchmark_rows": audit["published_benchmark_rows"],
            "added_op": op,
            "correctness": c["counts"],
            "benchmark": b["counts"],
            "benchmark_classification": b["classification"],
            "other_205_operator_records_unchanged": True,
        },
        ensure_ascii=False,
        indent=2,
    )
)
# The stage was renamed into place; drop the empty staging parent so .publishing stays transient.
shutil.rmtree(site / ".publishing" / stamp, ignore_errors=True)
