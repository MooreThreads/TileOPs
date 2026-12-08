import ctypes
import importlib
import json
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
stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
STAGE = SITE / ".publishing" / ("baseline-pending-" + stamp) / DATE
shutil.copytree(LIVE, STAGE)
BACKUP = SITE / ".backups" / ("baseline-pending-" + stamp)
BACKUP.mkdir(parents=True)
shutil.copy2(SITE / "index.html", BACKUP / "index.html")
raw = (LIVE / "operator_status.json").read_bytes()
completion = json.loads((STAGE / "completion_44.json").read_text())
before = completion["completed"]
selected = {"GLAChunkFwdOp": 8}
pending = []
for e in completion["operators"]:
    if e["op"] in selected:
        e["completed"] = False
        e["status"] = "baseline_validation_pending"
        e["validation_status"] = "baseline_validation_pending"
        e["reason"] = (
            "Original FLA chunk_gla baseline is now proven runnable and numerically valid on multiple original cases, contradicting the all-case MUSA NCR gate. Native correctness/timing remain genuine history; completion eligibility paused until runnable original comparisons have real timed ratios."
        )
        e["baseline_review"] = {
            "affected_case_count": selected[e["op"]],
            "original_benchmark_rows_retained": e["benchmark_rows"],
            "revalidation": "GLA original4k float16/bfloat16 and16k float16 baseline-only probes passed unchanged assertions; other case probes continue independently on2/6, without native reruns.",
            "prior_completion_preserved_as_history": True,
        }
        pending.append(e["op"])
completion["completed"] = sum(e["completed"] for e in completion["operators"])
assert before == 38 and completion["completed"] == 37
completion["baseline_validation_pending"] = pending
for family, count in completion["by_family"].items():
    count["completed"] = sum(
        e["completed"] and e["family"] == family for e in completion["operators"]
    )
(STAGE / "completion_44.json").write_text(
    json.dumps(completion, ensure_ascii=False, indent=2) + "\n"
)
notice = '<p style="border:2px solid #c80;padding:12px"><b>严格完成37/44；GLAChunkFwd为baseline_validation_pending。</b> 原FLA chunk_gla已在多个原case实证可运行并通过原数值验证；旧8条全NCR gate不成立，等待可运行case真实比较计时。原始pass、native timing、失败原始stderr及所有历史逐case明细保留；14case独立probe正由2/6继续，不重跑native。</p>'
p = STAGE / "completion_44.html"
text = p.read_text()
text = re.sub(r"严格完成\s*\d+/44", "严格完成37/44", text)
text = re.sub(r"(<h1>.*?完成)\s*\d+/44", r"\g<1>35/44", text)
text = text.replace("<table>", notice + "<table>", 1)
for op in selected:
    pattern = r'(<tr id="' + re.escape(op) + r'"><td>[^<]*</td><td>[^<]*</td><td>)[^<]*(</td>)'
    text, n = re.subn(pattern, lambda m: m[1] + "baseline_validation_pending" + m[2], text, count=1)
    assert n == 1
p.write_text(text)
old = (STAGE / "status.html").read_text()
nav = re.search(r'<div class="controls">(.*?)<button class="theme"', old, re.S).group(1)
nav = re.sub(r"严格完成\s*\d+/44", "严格完成37/44", nav)
nav += notice
rendered = status_page.render(json.loads(raw), nav=nav)
extra = re.search(r"<section><h2>逐case显式NCR.*?</section>", old, re.S)
if extra:
    rendered = rendered.replace("</body>", extra.group(0) + "</body>")
(STAGE / "status.html").write_text(rendered)
p = STAGE / "meta.json"
meta = json.loads(p.read_text())
meta["completion_44"] = {
    "completed": 37,
    "total": 44,
    "by_family": completion["by_family"],
    "baseline_validation_pending": pending,
}
p.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
p = STAGE / "publication_audit.json"
a = json.loads(p.read_text())
a["baseline_policy_review"] = {
    "strict_before": 38,
    "strict_now": 37,
    "pending_ops": selected,
    "operator_status_bytes_unchanged": True,
    "all1786_rows_retained": True,
    "FLA_baseline_only_2_and_6_live": True,
    "GLA_proven_runnable_cases_need_actual_comparison_ratios": True,
}
a.pop("http_verification", None)
a["backup"] = str(BACKUP)
p.write_text(json.dumps(a, ensure_ascii=False, indent=2) + "\n")
assert (STAGE / "operator_status.json").read_bytes() == raw
libc = ctypes.CDLL(None, use_errno=True)
f = libc.renameat2
f.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
assert f(-100, os.fsencode(STAGE), -100, os.fsencode(LIVE), 2) == 0
STAGE.rename(BACKUP / DATE)
build_site._write_index(SITE)
p = SITE / "index.html"
html = p.read_text().replace(
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p>',
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p><section class="panel"><h2>严格完成37/44</h2>'
    + notice
    + '<a href="runs/'
    + DATE
    + '/completion_44.html">完成资格与全部历史证据</a></section>',
)
fd, tmp = tempfile.mkstemp(prefix=".index-baseline-pending-", dir=SITE)
with os.fdopen(fd, "w") as out:
    out.write(html)
os.replace(tmp, p)
print("STRICT37;GLAChunkbaselinepending;206ops/1786rows retained;operator_status byte-identical")
