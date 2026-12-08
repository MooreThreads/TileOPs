import copy
import ctypes
import importlib
import json
import os
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

root = Path("/workspace/TileOPs")
sys.path.insert(0, str(root))
build_site = importlib.import_module("scripts.site").build_site
status_page = importlib.import_module("scripts.site").status_page

site = root / "dist/site"
live = site / "runs/2026-11-01"
stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
stage = site / ".publishing" / ("policy-" + stamp) / "2026-11-01"
shutil.copytree(live, stage)
backup = site / ".backups" / ("policy-" + stamp)
backup.mkdir(parents=True)
shutil.copy2(site / "index.html", backup / "index.html")
record_before = (live / "operator_status.json").read_bytes()
completion = json.loads((stage / "completion_44.json").read_text())
old = copy.deepcopy(completion)
before_count = completion["completed"]
ops = ["PagedKVCacheWriteFwdOp", "MLAKVCacheWriteFwdOp", "GLAChunkFwdOp"]
for e in completion["operators"]:
    if e["op"] in ops:
        e["completed"] = False
        e["status"] = "policy_validation_pending"
        e["validation_status"] = "policy_validation_pending"
        e["reason"] = (
            "Original chunk-decay case actually calls GLAChunkFwdOp; its new MUSA float64-bmm skip lacks established authorization. Mencius is revalidating the original case; GLAFwdOp unaffected."
            if e["op"] == "GLAChunkFwdOp"
            else "Uncommitted test changes added MUSA FP8 skips; authorization cannot be established. Original HEAD tests are being prepared for isolated revalidation. Historical correctness/benchmark rows and raw evidence retained."
        )
        e["policy_review"] = {
            "previously_completed": True,
            "test_skips_added": 1
            if e["op"] == "GLAChunkFwdOp"
            else (3 if e["op"] == "PagedKVCacheWriteFwdOp" else 7),
            "revalidation_status": "preparing isolated original-HEAD tests; GPU execution not started",
            "audit_url": "evidence/cache-test-policy-audit-20261101.json",
        }
completion["completed"] = sum(e["completed"] for e in completion["operators"])
assert completion["completed"] == 27
for family, counts in completion["by_family"].items():
    counts["completed"] = sum(
        e["completed"] and e["family"] == family for e in completion["operators"]
    )
completion["policy_validation_pending"] = ops
completion["published_at"] = datetime.now(UTC).isoformat()
(stage / "completion_44.json").write_text(
    json.dumps(completion, ensure_ascii=False, indent=2) + "\n"
)
(stage / "evidence").mkdir(exist_ok=True)
shutil.copy2(
    "/tmp/attention-cache-test-policy-audit-20261101.json",
    stage / "evidence/cache-test-policy-audit-20261101.json",
)
p = stage / "completion_44.html"
text = re.sub(r"完成\s*\d+/44", "完成27/44", p.read_text())
text = re.sub(r'<p style="border:2px solid #c80;padding:12px">.*?</p>', "", text, flags=re.S)
notice = '<p style="border:2px solid #c80;padding:12px"><b>严格完成27/44；另有3项 policy_validation_pending。</b> 两项 cache-write 被增加 MUSA FP8 skip，GLAChunkFwd 的原 chunk-decay case 被增加 FP64 skip，授权均无法证实。原始 HEAD 测试隔离重验准备中；GLAFwd 与 MoE 六项不受本次审计影响。历史实跑结果、benchmark与所有逐 case 明细保留，未改为 not_run。<a href="evidence/cache-test-policy-audit-20261101.json">审计证据</a></p>'
text = text.replace("<table>", notice + "<table>", 1)
for op in ops:
    pattern = r'(<tr id="' + re.escape(op) + r'">.*?<td>)(完成)(</td>)'
    text, n = re.subn(
        pattern,
        lambda m: m[1] + "policy_validation_pending（原始测试重验中）" + m[3],
        text,
        count=1,
        flags=re.S,
    )
    assert n == 1 if op == "GLAChunkFwdOp" else n in (0, 1)
p.write_text(text)
nav = (
    '<p><a href="../../index.html">首页</a> · <a href="completion_44.html"><b>严格完成27/44 + 3项policy_validation_pending</b></a></p>'
    + notice
)
(stage / "status.html").write_text(status_page.render(json.loads(record_before), nav=nav))
p = stage / "meta.json"
meta = json.loads(p.read_text())
meta["completion_44"] = {
    "completed": 27,
    "total": 44,
    "by_family": completion["by_family"],
    "policy_validation_pending": ops,
}
p.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
p = stage / "publication_audit.json"
audit = json.loads(p.read_text())
audit["policy_review"] = {
    "strict_completed_before": before_count,
    "strict_completed_now": 27,
    "pending_ops": ops,
    "operator_status_bytes_unchanged": True,
    "all_1671_case_rows_retained": True,
    "original_head_revalidation": "preparing; no GPU run yet",
    "backup": str(backup),
}
audit.pop("http_verification", None)
p.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
assert (stage / "operator_status.json").read_bytes() == record_before
libc = ctypes.CDLL(None, use_errno=True)
f = libc.renameat2
f.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
assert f(-100, os.fsencode(stage), -100, os.fsencode(live), 2) == 0
stage.rename(backup / "2026-11-01")
build_site._write_index(site)
p = site / "index.html"
text = p.read_text()
text = text.replace(
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p>',
    '<p class="subtitle">MUSA correctness and benchmark sweeps, published nightly.</p><section class="panel"><h2>严格完成27/44；3项policy_validation_pending</h2>'
    + notice
    + '<a href="runs/2026-11-01/completion_44.html">逐项严格完成清单与原始测试重验状态</a></section>',
)
text = text.replace(
    'href="evidence/cache-test-policy-audit-20261101.json"',
    'href="runs/2026-11-01/evidence/cache-test-policy-audit-20261101.json"',
)
p.write_text(text)
print(
    "strict 27/44; three pending; GLAFwd and six MoE unchanged; operator_status bytes and all 1671 rows preserved"
)
