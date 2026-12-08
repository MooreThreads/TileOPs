"""Atomic publication of five fully documented pair/policy resolutions."""

import ctypes
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("/workspace/TileOPs")
SITE = ROOT / "dist/site"
DATE = "2026-11-01"
LIVE = SITE / "runs" / DATE
stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
ISOLATED = SITE / ".publishing" / ("close-five-" + stamp)
ISOLATED.mkdir(parents=True)
shutil.copytree(LIVE, ISOLATED / "runs" / DATE)
for meta in (SITE / "runs").glob("*/meta.json"):
    if meta.parent.name != DATE:
        p = ISOLATED / "runs" / meta.parent.name / meta.name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(meta, p)
for name in ["operator_status.json", "profile_run.log"]:
    shutil.copy2(SITE / "runs/2026-10-30" / name, ISOLATED / "runs/2026-10-30" / name)
shutil.copy2(SITE / "index.html", ISOLATED / "index.html")


def load(p):
    return json.loads(p.read_text())


def dump(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


old_record = load(LIVE / "operator_status.json")
old_completion = load(LIVE / "completion_44.json")
assert old_completion["completed"] == 27
pairs = [
    (
        "PagedKVCacheWriteFwdOp",
        Path("/tmp/cache-original-head-validation-20261101"),
        Path("/tmp/attention-cache-final-20261101"),
    ),
    (
        "MLAKVCacheWriteFwdOp",
        Path("/tmp/cache-original-head-validation-20261101"),
        Path("/tmp/attention-cache-final-20261101"),
    ),
    (
        "GLAChunkFwdOp",
        Path("/workspace/TileOPs-linear-attention/.cache/linear-gla-fixed-gpu2-20261101"),
        Path("/workspace/TileOPs-linear-attention/.cache/linear-gla-fixed-gpu2-20261101"),
    ),
    (
        "DSADenseFwdOp",
        Path("/tmp/attn-dsa-nsa-device6-20261101"),
        Path("/tmp/attn-dsa-dense-final6-20261101"),
    ),
    (
        "GQADenseBwdOp",
        Path("/tmp/attn-gqa-bwd-final6-20261101"),
        Path("/tmp/attn-gqa-bwd-final6-20261101"),
    ),
]
# Independent exact mixed-NCR and supplemental original-test validation before any publication.
gqa = load(pairs[-1][2] / "benchmark/raw/GQADenseBwdOp/result.json")
assert len(gqa["rows"]) == 16
ncr = [r for r in gqa["rows"] if r["ratio"] is None]
assert (
    len(ncr) == 1
    and ncr[0]["name"] == "test_gqa_bwd_bench[llama-70b-long-bfloat16]"
    and ncr[0]["baseline_status"] == "no_comparable_reference"
    and ncr[0]["baseline_reason"].strip()
)
assert len([r for r in gqa["rows"] if r["ratio"] is not None]) == 15 and all(
    r["ratio"] > 0 for r in gqa["rows"] if r["ratio"] is not None
)
x = ET.parse(pairs[-1][2] / "benchmark/raw/GQADenseBwdOp/junit.xml")
props = {
    c.get("name"): {p.get("name"): p.get("value") for p in c.findall(".//property")}
    for c in x.findall(".//testcase")
}
assert props[ncr[0]["name"]]["baseline_reason"] == ncr[0]["baseline_reason"]
supp = Path("/workspace/TileOPs-linear-attention/.cache/gla-original-extreme-gpu2-20261101")
sup = load(supp / "result.json")
assert (
    sup["status"] == "PASS"
    and sup["counts"]["passed"] == 1
    and sup["counts"]["skipped"] == 0
    and sup["returncode"] == 0
)
original = subprocess.check_output(
    ["git", "show", sup["original_git_head"] + ":tests/ops/test_gla.py"],
    cwd="/workspace/TileOPs-linear-attention",
)
assert hashlib.sha256(original).hexdigest() == sup["original_test_sha256"]
for relative, h in sup["source_sha256_after"].items():
    assert sha(Path("/workspace/TileOPs-linear-attention") / relative) == h
for op, cr, br in pairs:
    subprocess.run(
        [
            sys.executable,
            str(SITE / ".publishing/publish_increment.py"),
            "--site-root",
            str(ISOLATED),
            "--op",
            op,
            "--correctness-run",
            str(cr),
            "--benchmark-run",
            str(br),
            "--date",
            DATE,
            "--replace",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
STAGE = ISOLATED / "runs" / DATE
completion = load(STAGE / "completion_44.json")
record = load(STAGE / "operator_status.json")
entries = {o["op"]: o for o in completion["operators"]}
oprecords = {o["op"]: o for o in record["operators"]}


def archive(op, source, relative):
    target = STAGE / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    entries[op]["raw_checksums_and_urls"][str(relative)] = {
        "url": str(relative),
        "sha256": sha(source),
    }


# Original HEAD full-file validation and its complete collection/config provenance.
cache = Path("/tmp/cache-original-head-validation-20261101")
pr = load(cache / "provenance.json")
progress = load(cache / "progress.json")
for op in ["PagedKVCacheWriteFwdOp", "MLAKVCacheWriteFwdOp"]:
    entry = entries[op]
    expected = 15 if op == "PagedKVCacheWriteFwdOp" else 30
    assert (
        entry["correctness_counts"]["passed"] == expected
        and entry["correctness_counts"]["skipped"] == 0
    )
    for file in [
        "provenance.json",
        "collection.json",
        "progress.json",
        "verified_pair.json",
        "runner.log",
    ]:
        archive(op, cache / file, Path("evidence/cache-original-head-validation-20261101") / file)
    names = [
        "tests/ops/test_paged_kv_cache_write.py",
        "tests/ops/test_mla_kv_cache_write.py",
        "conftest.py",
        "tests/conftest.py",
        "pyproject.toml",
    ]
    for relative in names:
        src = cache / "tree" / relative
        assert sha(src) == pr["original_files"][relative]["sha256"]
        archive(
            op,
            src,
            Path("evidence/cache-original-head-validation-20261101/original_HEAD") / relative,
        )
    for path, h in progress["ops"][op]["source_sha_before"].items():
        assert progress["ops"][op]["source_sha_after"][path] == h
    entry["policy_review"]["revalidation_status"] = (
        "resolved: complete original HEAD test file passed without any skips; current repo test edits left untouched"
    )
    entry["policy_review"]["resolution_run"] = str(cache)
    entry["reason"] = (
        "Original unmodified HEAD full-file correctness and existing unchanged native benchmark paired; previous test-policy gap resolved without altering repository tests."
    )
    entry["code_provenance"]["original_HEAD_validation"] = load(cache / "verified_pair.json")
# GLA supplement is a real one-case run, never synthesized into a full suite raw.
op = "GLAChunkFwdOp"
for name in ["result.json", "junit.xml", "pytest.log"]:
    archive(op, supp / name, Path("evidence/gla-original-extreme-gpu2-20261101") / name)
headcopy = STAGE / "evidence/gla-original-extreme-gpu2-20261101/original_HEAD_test_gla.py"
headcopy.write_bytes(original)
entries[op]["raw_checksums_and_urls"]["GLA_original_HEAD_test_file"] = {
    "url": str(headcopy.relative_to(STAGE)),
    "sha256": sha(headcopy),
}
entries[op]["supplemental_correctness"] = {
    "counts": sup["counts"],
    "original_nodeid": sup["original_nodeid"],
    "original_test_sha256": sup["original_test_sha256"],
    "scope": sup["scope"],
    "result_url": "evidence/gla-original-extreme-gpu2-20261101/result.json",
}
entries[op]["policy_review"]["revalidation_status"] = (
    "resolved: original uniquely added-skipped case passed; retained 10-pass prior suite plus 1-pass original supplemental case; no claim of a new whole-suite run"
)
entries[op]["reason"] = (
    "Existing 10-pass correctness supplemented by the exact original HEAD extreme-decay case (1 pass, 0 skip); prior sole unauthorized skip gap resolved; unchanged 8-pass benchmark retained."
)
oprecords[op]["correctness"]["supplemental_correctness"] = entries[op]["supplemental_correctness"]
# DSA historical source hashes are unavailable; explicit same-implementation attestation is not a forged snapshot.
op = "DSADenseFwdOp"
dsa_attestation = {
    "source": "Hubble freeze confirmation relayed explicitly by main agent/user in this session",
    "scope": [
        "src/tileops/musa/kernels/attention/sparse.py",
        "src/tileops/musa/kernels/attention/dsa_prefix.py",
        "src/tileops/_kernels/attention/dsa/decode.py",
    ],
    "statement": "Same native/helper implementation frozen across correctness and final benchmark collection.",
    "historical_source_sha_snapshot": "unavailable; not fabricated",
    "compiled_artifact_comparison": "Previously archived comparison has two exact shared source+host+binary groups; not falsely represented as coverage of all variants.",
}
repo = Path("/workspace/TileOPs-attention")
dsa_attestation["current_source_sha256"] = {p: sha(repo / p) for p in dsa_attestation["scope"]}
entries[op]["code_provenance"]["same_implementation_attestation"] = dsa_attestation
entries[op]["reason"] = (
    "8-pass correctness and 17-pass benchmark paired by Hubble same-implementation freeze attestation; historical source SHA snapshot explicitly unavailable."
)
dump(
    STAGE / "evidence/attn-dsa-dense-final6-20261101/same_implementation_attestation.json",
    dsa_attestation,
)
archive(
    op,
    STAGE / "evidence/attn-dsa-dense-final6-20261101/same_implementation_attestation.json",
    Path("evidence/attn-dsa-dense-final6-20261101/attestation_copy.json"),
)
# GQA explicit user exception + machine-generated CPU evidence + original failure; large tensors stay local.
op = "GQADenseBwdOp"
native = repo / "src/tileops/musa/kernels/attention/gqa_bwd.py"
assert sha(native) == "cf8bb531139d631ed618fc2dee95a93ed5ecab9a67d0902044becf653d7d8933"
diagroot = repo / ".cache/gqa-bwd-fp64-seed1235-20261101"
review = load(diagroot / "root_cause_review.json")
assert review["source_diagnostic_sha256"] == sha(diagroot / "diagnostic.json")
for name in ["diagnostic.json", "root_cause_review.json"]:
    archive(op, diagroot / name, Path("evidence/gqa-bwd-original-vendor-failure") / name)
archive(
    op,
    repo / ".cache/gqa-bwd-sdpa-normal-20261101/benchmark/logs/GQADenseBwdOp.log",
    Path("evidence/gqa-bwd-original-vendor-failure/original_full_benchmark.log"),
)
archive(op, native, Path("evidence/attn-gqa-bwd-final6-20261101/native-source/gqa_bwd.py"))
approval = {
    "source": "explicit user/main-agent approval in this session",
    "case": "test_gqa_bwd_bench[llama-70b-long-bfloat16]",
    "scope": "Only this MUSA BF16 vendor baseline comparison may be no_comparable_reference; unchanged native numerical oracle/tolerances still required; 15 other case ratios preserved.",
    "native_sha256": sha(native),
    "same_native_attestation": "Hubble native freeze confirmation relayed by main agent/user",
    "large_tensor_artifacts": "inputs.pt and outputs.pt are not copied to the website; hashes, source paths, seed, shape and FP64 formula are retained in diagnostic.json.",
}
dump(STAGE / "evidence/attn-gqa-bwd-final6-20261101/user_approval.json", approval)
entries[op]["code_provenance"]["user_approved_single_case_ncr"] = approval
archive(
    op,
    STAGE / "evidence/attn-gqa-bwd-final6-20261101/user_approval.json",
    Path("evidence/attn-gqa-bwd-final6-20261101/user_approval_archived.json"),
)
# Verify immutable history and retain policy audit as history while clearing pending flags only for resolved entries.
assert completion["completed"] == 32 and len(record["operators"]) == 206
assert not completion["policy_validation_pending"]
selected = {p[0] for p in pairs}
before = {o["op"]: o for o in old_record["operators"]}
assert all(o == before[o["op"]] for o in record["operators"] if o["op"] not in selected)
rowcount = sum(len(o["benchmark"]["rows"]) for o in record["operators"])
assert rowcount == 1704
base = load(SITE / "runs/2026-10-30/operator_status.json")
assert all(
    {r["name"] for r in o["benchmark"]["rows"]}
    <= {r["name"] for r in oprecords[o["op"]]["benchmark"]["rows"]}
    for o in base["operators"]
)
dump(STAGE / "completion_44.json", completion)
dump(STAGE / "operator_status.json", record)
# Replace stale pending notices with a transparent resolution; show per-case NCR reasons in both views.
p = STAGE / "completion_44.html"
page = p.read_text()
page = re.sub(r'<p style="border:2px solid #c80;padding:12px">.*?</p>', "", page, flags=re.S)
notice = '<p style="border:2px solid rgb(34, 136, 119);padding:12px"><b>严格完成32/44；原3项policy gap已补齐。</b> Paged HEAD原文件15/15、MLA HEAD原文件30/30均零skip；GLAChunk保留原10-pass套件，并单列HEAD原始极端衰减case的1-pass补证，非整套重跑。DSA依Hubble冻结确认配对。GQA保15真实ratio及用户仅对精确case许可的1条NCR；原vendor失败与CPU证据保留。全部历史数据保留。</p>'
page = page.replace("<table>", notice + "<table>", 1)
p.write_text(page)
import_module = importlib.import_module

sys.path.insert(0, str(ROOT))
status_page = import_module("scripts.site.status_page")
build_site = import_module("scripts.site.build_site")
nav = (
    '<p><a href="../../index.html">首页</a> · <a href="completion_44.html">严格完成32/44 / 逐项证据</a></p>'
    + notice
)
mixed_rows = []
for o in record["operators"]:
    for r in o["benchmark"]["rows"]:
        if r.get("baseline_status") == "no_comparable_reference" and r.get("baseline_reason"):
            import html

            mixed_rows.append(
                "<tr><td>"
                + html.escape(o["op"])
                + "</td><td>"
                + html.escape(r["name"])
                + "</td><td>"
                + str(r["tileops_device_busy_ms"])
                + "</td><td>"
                + str(r.get("ratio"))
                + "</td><td>"
                + html.escape(r["baseline_reason"])
                + "</td></tr>"
            )
extra = (
    "<section><h2>逐case显式NCR（不伪填ratio）</h2><table><tr><th>op</th><th>case</th><th>MUPTI ms</th><th>ratio</th><th>原始原因</th></tr>"
    + "".join(mixed_rows)
    + "</table></section>"
)
status = status_page.render(record, nav=nav)
status = status.replace("</body>", extra + "</body>")
(STAGE / "status.html").write_text(status)
p = STAGE / "meta.json"
meta = load(p)
meta["completion_44"] = {
    "completed": 32,
    "total": 44,
    "by_family": completion["by_family"],
    "policy_validation_pending": [],
}
dump(p, meta)
backup = SITE / ".backups" / ("close-five-" + stamp)
backup.mkdir(parents=True)
shutil.copy2(SITE / "index.html", backup / "index.html")
p = STAGE / "publication_audit.json"
audit = load(p)
audit["atomic_resolution_batch"] = {
    "previous_strict_completed": 27,
    "strict_completed": 32,
    "ops": [x[0] for x in pairs],
    "original_HEAD_cache_full_file_results": {"Paged": 15, "MLA": 30},
    "GLA_supplement_only": True,
    "DSA_historical_SHA_unavailable_disclosed": True,
    "GQA_15_ratio_1_exact_approved_NCR": True,
    "other_201_operator_records_unchanged": True,
    "base_case_history_retained": True,
    "benchmark_rows": rowcount,
    "backup": str(backup),
}
audit["backup"] = str(backup)
audit.pop("http_verification", None)
dump(p, audit)
# All five resolutions go live in one directory exchange.
libc = ctypes.CDLL(None, use_errno=True)
f = libc.renameat2
f.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
assert f(-100, os.fsencode(STAGE), -100, os.fsencode(LIVE), 2) == 0
STAGE.rename(backup / DATE)
build_site._write_index(SITE)
p = SITE / "index.html"
page = p.read_text()
banner = (
    '<section class="panel"><h2>严格完成32/44</h2>'
    + notice
    + '<a href="runs/'
    + DATE
    + '/completion_44.html">32项完整证据；206个operator / '
    + str(rowcount)
    + "条benchmark明细</a></section>"
)
page = page.replace(
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p>',
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p>' + banner,
)
fd, tmp = tempfile.mkstemp(prefix=".index32-", dir=SITE)
with os.fdopen(fd, "w") as file:
    file.write(page)
os.replace(tmp, p)
print(
    json.dumps(
        {
            "strict_completed": 32,
            "operators": 206,
            "benchmark_rows": rowcount,
            "resolved": [x[0] for x in pairs],
            "backup": str(backup),
        },
        ensure_ascii=False,
    )
)
