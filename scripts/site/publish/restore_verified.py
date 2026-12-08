"""Offline publication from existing evidence only; writes exclusively beneath dist/site."""

import copy
import hashlib
import html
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
common = importlib.import_module("scripts.status").common

SITE = ROOT / "dist/site"
BASE = SITE / "runs/2026-10-30"
base = json.loads((BASE / "operator_status.json").read_text())
prior = json.loads((SITE / "runs/2026-10-31/operator_status.json").read_text())
manifest = common.load_manifest()
scope = {
    op: entry
    for op, entry in manifest.items()
    if entry.get("family") in {"moe", "linear_attention", "attention"}
}
assert Counter(v["family"] for v in scope.values()) == {
    "moe": 12,
    "linear_attention": 10,
    "attention": 22,
}
selected = {
    "MoEPermuteAlignFwdOp": "moe-permute-status-20261031",
    "MoEPrePermuteFwdOp": "moe-remaining-20261031",
    "MoEPostPermuteFwdOp": "moe-remaining-20261031",
    "DeltaNetFwdOp": "linear-remaining-20261031",
    "DeltaNetRecurrentFwdOp": "linear-remaining-20261031",
    "GLARecurrentFwdOp": "linear-remaining-20261031",
    "PagedKVCacheGatherFwdOp": "attention-remaining-20261031",
    "TopKSelectFwdOp": "attention-simple-bench-20261031",
    "FP8LightningIndexerFwdOp": "attention-simple-bench-20261031",
    "MergeAttentionStatesFwdOp": "attention-cache-merge-20261101",
    "PagedKVCacheWriteFwdOp": "attention-cache-final-20261101",
    "MLAKVCacheWriteFwdOp": "attention-cache-final-20261101",
}
quant = [o["op"] for o in base["operators"] if o["family"] == "quantization"]
quant_updates = {op: "quant-status-20261031" for op in quant if op != "INT4QuantPerGroupFwdOp"}
now = datetime.now(UTC).isoformat()
stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
backup = SITE / ".backups" / stamp
backup.mkdir(parents=True)
shutil.copytree(SITE / "runs/2026-10-31", backup / "2026-10-31")
shutil.copy2(SITE / "index.html", backup / "index.html")
if (SITE / "runs/2026-11-01").exists():
    shutil.copytree(SITE / "runs/2026-11-01", backup / "2026-11-01")
work = SITE / ".publishing" / stamp
work.mkdir(parents=True)


def read(path):
    return json.loads(path.read_text())


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_paths(run, op):
    r = Path("/tmp") / run
    croot = (
        Path("/tmp/attention-cache-compatible-20261101")
        if run == "attention-cache-final-20261101"
        and op in {"PagedKVCacheWriteFwdOp", "MLAKVCacheWriteFwdOp"}
        else r
    )
    return croot / "correctness/raw/ops" / f"{op}.json", r / "benchmark/raw" / op / "result.json"


def validate(run, op, native=True):
    cp, bp = pair_paths(run, op)
    c, b = read(cp), read(bp)
    assert c["status"] == "PASS" and c["returncode"] == 0 and not c["timed_out"], op
    assert c["counts"]["passed"] > 0 and not any(
        c["counts"][k] for k in ["failed", "error", "unknown"]
    ), op
    assert b["returncode"] == 0 and not b["timed_out"], op
    assert b["counts"]["passed"] > 0 and not any(
        b["counts"][k] for k in ["failed", "skipped", "error"]
    ), op
    assert b["classification"]["status"] in {"meets_80", "below_80", "no_comparable_reference"}, op
    assert c["git_head"] == b["git_head"], op
    assert len(b["rows"]) == b["counts"]["passed"], op
    root = Path("/tmp") / run
    j = ET.parse(root / "benchmark/raw" / op / "junit.xml")
    cases = j.findall(".//testcase")
    assert (
        len(cases) == len(b["rows"])
        and not j.findall(".//failure")
        and not j.findall(".//error")
        and not j.findall(".//skipped")
    ), op
    props = {
        v.get("name"): {p.get("name"): p.get("value") for p in v.findall(".//property")}
        for v in cases
    }
    for row in b["rows"]:
        assert (
            row["state"] == "passed"
            and row["reported_op"] == op
            and row["tileops_device_busy_ms"] > 0
        ), op
        assert row.get("timing") == "mupti", op
        assert props[row["name"]]["op"] == op, op
        assert (
            abs(float(props[row["name"]]["tileops_device_busy_ms"]) - row["tileops_device_busy_ms"])
            < 1e-8
        ), op
        if row.get("ratio") is not None:
            assert abs(float(props[row["name"]]["baseline_ratio"]) - row["ratio"]) < 1e-8, op
    cj = ET.parse(cp.parents[3] / "correctness/junit" / f"{op}.xml")
    assert not cj.findall(".//failure") and not cj.findall(".//error"), op
    profile = parse_profile_log(root / "benchmark/raw" / op / "profile_run.log")
    native_rows = [r for r in profile.rows if r.op == op and r.tag.startswith("tileops")]
    assert len(native_rows) == len(b["rows"]), op
    assert all(float(r.metrics["device_busy_ms"]) > 0 for r in native_rows), op
    passed = [case for case in c["cases"] if case["outcome"] == "passed"]
    if native:
        assert any(
            op in case.get("executed", []) and not case.get("torch_musa") for case in passed
        ), op
    return c, b


validated = {
    op: validate(run, op)
    for op, run in (
        selected | quant_updates | {"INT4QuantPerGroupFwdOp": "int4-review-20261031"}
    ).items()
}


def overlay(record, op, c, b):
    out = copy.deepcopy(record)
    out["correctness"] = {
        "status": "supported",
        "supported": True,
        "cases_total": sum(c["counts"].values()),
        **c["counts"],
        "elapsed_seconds": c["seconds"],
        "evidence": str(c["counts"]),
    }
    out["benchmark"] = {
        **copy.deepcopy(b["classification"]),
        "elapsed_seconds": b["elapsed_seconds"],
        "baselines": sorted(
            {r.get("baseline_tag", "") for r in b["rows"] if r.get("ratio") is not None}
        ),
        "rows": copy.deepcopy(b["rows"]),
    }
    out["overall"] = "supported" if b["classification"]["status"] == "meets_80" else "correct_only"
    return out


def archive(stage, run, op):
    root = Path("/tmp") / run
    Path("evidence") / run
    files = [
        Path("correctness/raw/ops") / f"{op}.json",
        Path("correctness/raw/ops") / f"{op}.cases.json",
        Path("correctness/junit") / f"{op}.xml",
        Path("correctness/logs") / f"{op}.log",
        Path("benchmark/raw") / op / "result.json",
        Path("benchmark/raw") / op / "junit.xml",
        Path("benchmark/raw") / op / "profile_run.log",
        Path("benchmark/logs") / f"{op}.log",
        Path("correctness/summary.json"),
        Path("benchmark/summary.json"),
    ]
    archived = {}
    for relative in files:
        srcroot = (
            Path("/tmp/attention-cache-compatible-20261101")
            if run == "attention-cache-final-20261101"
            and op in {"PagedKVCacheWriteFwdOp", "MLAKVCacheWriteFwdOp"}
            and relative.parts[0] == "correctness"
            else root
        )
        actual_prefix = Path("evidence") / srcroot.name
        src = srcroot / relative
        if src.exists():
            dst = stage / actual_prefix / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            archived[str(relative)] = {"url": str(actual_prefix / relative), "sha256": digest(src)}
    return archived


def split_profile(path):
    text = path.read_text()
    matches = list(re.finditer(r"^## (?!Environment\s*$)(.+)$", text, re.M))
    return text[: matches[0].start()], {
        m.group(1): text[
            m.start() : matches[i + 1].start() if i + 1 < len(matches) else len(text)
        ].rstrip()
        for i, m in enumerate(matches)
    }


# Every incomplete entry cites a concrete existing run; it is never inferred from base not_run.
preferred = {
    op: {
        "moe": "moe-remaining-20261031",
        "linear_attention": "linear-remaining-20261031",
        "attention": "attention-remaining-20261031",
    }[v["family"]]
    for op, v in scope.items()
}
preferred.update(
    {
        "GQADenseBwdOp": "gqa-bwd-retry-20261031",
        "DSADenseFwdOp": "dsa-remaining-20261031",
        "DSAPagedFwdOp": "dsa-remaining-20261031",
        "MHAPagedFwdOp": "mha-paged-only-20261031",
        "NSATopKVarlenFwdOp": "nsa-topk-only-20261031",
    }
)
# Use other formal operator-level raw only to explain missing/incomplete entries, not to promote them.
for op in scope:
    if op in selected:
        continue
    cp, bp = pair_paths(preferred[op], op)
    if not cp.exists() and not bp.exists():
        choices = []
        for candidate in Path("/tmp").glob(f"*/correctness/raw/ops/{op}.json"):
            choices.append((candidate.stat().st_mtime, candidate.parents[3].name))
        if choices:
            preferred[op] = max(choices)[1]


def completion(stage, date, active):
    entries = []
    for op, definition in sorted(scope.items(), key=lambda kv: (kv[1]["family"], kv[0])):
        completed = op in active
        run = active.get(op, preferred[op])
        cp, bp = pair_paths(run, op)
        c = read(cp) if cp.exists() else None
        b = read(bp) if bp.exists() else None
        urls = archive(stage, run, op)
        if completed:
            c, b = validated[op]
            reason = "paired formal correctness and benchmark completed"
        else:
            reasons = []
            if c is None:
                reasons.append("missing operator-level formal correctness raw")
            elif c.get("status") != "PASS" or c.get("counts", {}).get("passed", 0) == 0:
                reasons.append("correctness: " + str(c.get("status")))
            if b is None:
                reasons.append("missing completed formal benchmark raw")
            elif b.get("classification", {}).get("status") not in {
                "meets_80",
                "below_80",
                "no_comparable_reference",
            }:
                reasons.append("benchmark: " + str(b.get("classification", {}).get("status")))
            else:
                reasons.append("pair not accepted for completion in this publication")
            reason = "; ".join(reasons)
        entries.append(
            {
                "op": op,
                "family": definition["family"],
                "completed": completed,
                "baseline_three": op
                in {"MoEPermuteAlignFwdOp", "MoEPrePermuteFwdOp", "MoEPostPermuteFwdOp"},
                "run_id": run,
                "correctness_run_id": cp.parents[3].name if cp.exists() else None,
                "benchmark_run_id": bp.parents[3].name if bp.exists() else None,
                "reason": reason,
                "correctness_status": c.get("status") if c else "missing",
                "correctness_counts": c.get("counts") if c else None,
                "benchmark_status": b.get("classification", {}).get("status") if b else "missing",
                "benchmark_counts": b.get("counts") if b else None,
                "benchmark_rows": len(b.get("rows", [])) if b else 0,
                "median_ratio": b.get("classification", {}).get("median_ratio") if b else None,
                "raw_checksums_and_urls": urls,
                "code_provenance": {
                    "correctness_git_head": c.get("git_head") if c else None,
                    "benchmark_git_head": b.get("git_head") if b else None,
                    "correctness_fingerprint": c.get("source_fingerprint") if c else None,
                    "benchmark_fingerprint": b.get("source_fingerprint") if b else None,
                },
            }
        )
    counts = {
        family: {
            "total": sum(v["family"] == family for v in entries),
            "completed": sum(v["family"] == family and v["completed"] for v in entries),
        }
        for family in ["moe", "linear_attention", "attention"]
    }
    payload = {
        "result_date": date,
        "published_at": now,
        "scope": "manifest moe + linear_attention + attention; quantization excluded",
        "manifest_counts": {"moe": 12, "linear_attention": 10, "attention": 22},
        "total": 44,
        "baseline_completed": 3,
        "completed": sum(v["completed"] for v in entries),
        "by_family": counts,
        "completion_rule": "native op execution evidence; operator-scoped correctness PASS with at least one native passing case; formal benchmark returncode=0, no timeout/failure/error/skip, all rows have positive MUPTI timings; below_80 still counts as run-complete; no_comparable_reference allowed; no test-only completion",
        "operators": entries,
    }
    dump(stage / "completion_44.json", payload)
    rows = []
    for entry in entries:
        links = []
        for relative, value in entry["raw_checksums_and_urls"].items():
            if (
                relative.endswith("result.json")
                or relative.endswith("/" + entry["op"] + ".json")
                or relative.endswith("junit.xml")
                or relative.endswith("/" + entry["op"] + ".xml")
                or relative.endswith("profile_run.log")
            ):
                links.append(f'<a href="{html.escape(value["url"])}">{html.escape(relative)}</a>')
        cc = entry["correctness_counts"] or {}
        bc = entry["benchmark_counts"] or {}
        details = ""
        if entry["completed"]:
            case_rows = validated[entry["op"]][1]["rows"]
            details = (
                "<details><summary>benchmark "
                + str(len(case_rows))
                + " rows</summary><table><tr><th>case</th><th>device_busy_ms</th><th>ratio</th></tr>"
                + "".join(
                    "<tr><td>"
                    + html.escape(r["name"])
                    + "</td><td>"
                    + str(r["tileops_device_busy_ms"])
                    + "</td><td>"
                    + str(r.get("ratio"))
                    + "</td></tr>"
                    for r in case_rows
                )
                + "</table></details>"
            )
        rows.append(
            '<tr id="'
            + entry["op"]
            + '"><td>'
            + entry["family"]
            + "</td><td>"
            + entry["op"]
            + "</td><td>"
            + ("完成" if entry["completed"] else "未完成")
            + "</td><td>"
            + html.escape(entry["correctness_status"])
            + " "
            + html.escape(str(cc))
            + "</td><td>"
            + html.escape(entry["benchmark_status"])
            + " "
            + html.escape(str(bc))
            + "</td><td>"
            + html.escape(entry["reason"])
            + "<br>"
            + "<br>".join(links)
            + details
            + "</td></tr>"
        )
    page = (
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>MUSA strict completion '
        + date
        + "</title><style>body{font:14px sans-serif;margin:24px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px;vertical-align:top}td:nth-child(6){max-width:650px;overflow-wrap:anywhere}</style><h1>三类严格配对完成 "
        + str(payload["completed"])
        + "/44</h1><p>结果日期 "
        + date
        + '；manifest：MoE 12 + linear attention 10 + attention 22。quantization 不计入。基准 3 为 MoE 三个。<a href="../../index.html">首页</a> · <a href="status.html">206 operator 状态</a> · <a href="completion_44.json">完整 JSON 证据</a></p><p>benchmark below_80 仍属实际完成；不把 benchmark skipped、failed、timeout、OOM 或仅 correctness 通过计为完成。性能阈值与适配完成分别统计。</p><table><tr><th>family</th><th>operator</th><th>完成</th><th>correctness</th><th>benchmark</th><th>原因、正式 raw 与逐 case 明细</th></tr>'
        + "".join(rows)
        + "</table></html>"
    )
    (stage / "completion_44.html").write_text(page)
    return payload


def build_date(date, active, old_stage=None):
    stage = work / date
    shutil.copytree(SITE / "runs/2026-10-31" if old_stage is None else old_stage, stage)
    if (stage / "publication_audit.json").exists():
        shutil.copy2(stage / "publication_audit.json", stage / "publication_audit.previous.json")
    merged = copy.deepcopy(prior)
    by_op = {o["op"]: o for o in merged["operators"]}
    base_ops = {o["op"]: o for o in base["operators"]}
    # Restore only specifically validated operators; never regenerate all operators from manifest.
    for op, run in (quant_updates | active).items():
        c, b = validated[op]
        if op in quant_updates:
            source = next(
                o
                for o in read(Path("/tmp") / run / "operator_status.json")["operators"]
                if o["op"] == op
            )
            by_op[op] = copy.deepcopy(source)
        else:
            by_op[op] = overlay(by_op[op], op, c, b)
        archive(stage, run, op)
        dump(stage / "evidence/base-2026-10-30" / f"{op}.json", base_ops[op])
    # INT4: retain the previously published ratio record; attach the later noncomparable review independently.
    assert by_op["INT4QuantPerGroupFwdOp"] == base_ops["INT4QuantPerGroupFwdOp"]
    archive(stage, "int4-review-20261031", "INT4QuantPerGroupFwdOp")
    for op in quant:
        dump(stage / "evidence/base-2026-10-30" / f"{op}.json", base_ops[op])
    merged["operators"] = [by_op[o["op"]] for o in prior["operators"]]
    assert len(merged["operators"]) == 206 and len(by_op) == 206
    changed = set(quant_updates) | set(active)
    assert all(
        by_op[k] == v
        for k, v in {o["op"]: o for o in prior["operators"]}.items()
        if k not in changed
    )
    for op, o in base_ops.items():
        assert {r["name"] for r in o["benchmark"]["rows"]} <= {
            r["name"] for r in by_op[op]["benchmark"]["rows"]
        }
    merged["generated_at"] = now
    merged["run_id"] = "verified-cumulative-" + date
    merged["benchmark_run_id"] = "base-20261030+paired-historical-overlays"
    merged["source"]["publication"] = {
        "result_date": date,
        "base_record_sha256": digest(BASE / "operator_status.json"),
        "restore_sources": quant_updates | active,
        "quant_int4_policy": "retain published base comparison; archive later no_comparable_reference review without replacing old ratios",
        "published_at": now,
        "all_nonselected_records_preserved": True,
        "mixed_provenance": True,
    }
    merged["summary"] = {
        "ops_total": 206,
        "manifest": dict(Counter(o["manifest_status"] for o in merged["operators"])),
    }
    for key in ["correctness", "benchmark", "overall"]:
        merged["summary"][key] = dict(
            sorted(
                Counter(
                    o[key]["status"] if key != "overall" else o[key] for o in merged["operators"]
                ).items()
            )
        )
    completion_payload = completion(stage, date, active)
    dump(stage / "operator_status.json", merged)
    # Preserve each base profile section in a published standalone history, update cumulative primary sections only for validated measurements.
    (stage / "evidence/base-2026-10-30").mkdir(parents=True, exist_ok=True)
    shutil.copy2(BASE / "profile_run.log", stage / "evidence/base-2026-10-30/profile_run.log")
    header, profiles = split_profile(BASE / "profile_run.log")
    for op, run in (quant_updates | active).items():
        _, part = split_profile(Path("/tmp") / run / "benchmark/raw" / op / "profile_run.log")
        assert op in part
        profiles[op] = part[op]
    (stage / "profile_run.log").write_text(
        re.sub(r"^Generated:.*$", f"Generated: {now}", header, flags=re.M).rstrip()
        + "\n\n"
        + "\n\n".join(profiles[k] for k in sorted(profiles))
        + "\n"
    )
    # Keep a visible quant history with both 10-30 baseline and 10-31 formal per-case measurements.
    qrows = []
    for op in quant:
        c, b = validated[op]
        old = base_ops[op]["benchmark"]["rows"]
        latest = b["rows"]
        for label, rows_ in [("2026-10-30 published base", old), ("2026-10-31 formal raw", latest)]:
            qrows.extend(
                "<tr><td>"
                + op
                + "</td><td>"
                + label
                + "</td><td>"
                + html.escape(r["name"])
                + "</td><td>"
                + str(r.get("tileops_device_busy_ms"))
                + "</td><td>"
                + str(r.get("ratio"))
                + "</td></tr>"
                for r in rows_
            )
    (stage / "quant_history.html").write_text(
        '<!doctype html><meta charset="utf-8"><h1>Quant 已发布历史逐条明细（不计三类44）</h1><p>不重跑、不改代码。INT4 保留旧比较值；新无 reference 记录独立保存。<a href="status.html">状态页</a></p><table border="1"><tr><th>op</th><th>provenance</th><th>case</th><th>ms</th><th>ratio</th></tr>'
        + "".join(qrows)
        + "</table>"
    )
    nav = f'<p><a href="../../index.html">首页</a> · <a href="completion_44.html"><b>三类严格配对完成 {len(active)}/44</b></a> · <a href="quant_history.html">quant 历史明细（不计44）</a> · <a href="publication_audit.json">发布核验</a></p><p>结果日期 {date}。以 10-30 的206条base为基础，保留此前经验证增量；性能门槛通过数不等于适配完成数。</p>'
    (stage / "status.html").write_text(status_page.render(merged, nav=nav))
    for command in [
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
            str(BASE / "operator_status.json"),
            "--output",
            str(stage / "regression.html"),
            "--nav",
            nav,
        ],
    ]:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
    meta = copy.deepcopy(read(stage / "meta.json"))
    meta.update(
        run_id=merged["run_id"],
        date=date,
        record_run_id=merged["run_id"],
        benchmark_run_id=merged["benchmark_run_id"],
        generated_at=now,
        built_at=now,
        source=merged["source"],
        summary=merged["summary"],
        errors=[],
    )
    meta["completion_44"] = {
        "completed": len(active),
        "total": 44,
        "by_family": completion_payload["by_family"],
    }
    dump(stage / "meta.json", meta)
    audit = {
        "published_at": now,
        "result_date": date,
        "base_date": "2026-10-30",
        "operator_total": 206,
        "base_benchmark_rows": 1395,
        "published_benchmark_rows": sum(len(o["benchmark"]["rows"]) for o in merged["operators"]),
        "all_base_case_names_preserved": True,
        "base_record_byte_preserved": digest(BASE / "operator_status.json"),
        "base_profile_sha256": digest(BASE / "profile_run.log"),
        "restored_historical_operators": {
            op: run
            for op, run in active.items()
            if op
            not in {"TopKSelectFwdOp", "FP8LightningIndexerFwdOp", "MergeAttentionStatesFwdOp"}
        },
        "existing_topk_fp8_preserved": all(
            by_op[op] == next(o for o in prior["operators"] if o["op"] == op)
            or by_op[op]["benchmark"]["rows"] == validated[op][1]["rows"]
            for op in ["TopKSelectFwdOp", "FP8LightningIndexerFwdOp"]
        ),
        "quant_history_preserved": 10,
        "quant_1031_restored": 9,
        "int4_published_comparison_preserved": True,
        "completed_44": len(active),
        "by_family": completion_payload["by_family"],
        "paired_evidence": "completion_44.json",
        "quant_evidence": "quant_history.html",
        "backup": str(backup),
        "no_tests_run": True,
        "no_kernel_or_benchmark_code_changed": True,
    }
    dump(stage / "publication_audit.json", audit)
    return stage, audit


active31 = {
    op: run
    for op, run in selected.items()
    if op not in {"MergeAttentionStatesFwdOp", "PagedKVCacheWriteFwdOp", "MLAKVCacheWriteFwdOp"}
}
stage31, audit31 = build_date("2026-10-31", active31)
stage01, audit01 = build_date("2026-11-01", selected, stage31)
assert audit31["published_benchmark_rows"] == 1485 and audit01["published_benchmark_rows"] == 1508
assert audit31["completed_44"] == 9 and audit01["completed_44"] == 12
# Store the pre-publication differences and the explicit formal validation selection.
dump(
    stage01 / "restoration_diff.json",
    {
        "backup_limitation": "Previous publisher backups already contain only TopKSelect/FP8. Earlier snapshots and paired raw recovered separately.",
        "historical_snapshot_sources": [
            "/tmp/operator_status-20261031-merged.json",
            "/tmp/operator_status-20261031-v3.json",
            "/tmp/tileops-site-restore-20261031/original-31.json",
        ],
        "accepted": {
            op: {
                "run": run,
                "correctness_counts": validated[op][0]["counts"],
                "benchmark_counts": validated[op][1]["counts"],
                "classification": validated[op][1]["classification"],
            }
            for op, run in selected.items()
        },
        "quant_history_policy": audit01["int4_published_comparison_preserved"],
        "unselected_operators_not_recomputed": True,
    },
)
# Publish both prepared cumulative records; do not overwrite historical 10-30 or other dates.
for date, stage in [("2026-10-31", stage31), ("2026-11-01", stage01)]:
    target = SITE / "runs" / date
    if target.exists():
        target.rename(backup / ("replaced-" + date))
    stage.rename(target)
build_site._write_index(SITE)
index = SITE / "index.html"
text = index.read_text()
banner = '<section class="panel"><h2>三类严格配对完成 12/44</h2><p>MoE 3/12 · linear attention 3/10 · attention 6/22；不含 quantization。<a href="runs/2026-11-01/completion_44.html">44项逐一证据与113条完成benchmark明细</a> · <a href="runs/2026-11-01/publication_audit.json">发布核验</a></p></section>'
text = text.replace(
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p>',
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p>' + banner,
)
index.write_text(text)
print(json.dumps({"restored_1031": audit31, "latest_1101": audit01}, ensure_ascii=False, indent=2))
