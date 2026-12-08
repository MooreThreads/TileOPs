"""Prepare the two accepted pairs in isolation, then atomically exchange the live run."""

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

root = Path("/workspace/TileOPs")
site = root / "dist/site"
date = "2026-11-01"
live = site / "runs" / date
stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
isolated = site / ".publishing" / ("pair-" + stamp)
isolated.mkdir(parents=True)
# Preserve the complete current run and all historical navigation metadata.
shutil.copytree(live, isolated / "runs" / date)
for meta in (site / "runs").glob("*/meta.json"):
    if meta.parent.name != date:
        dst = isolated / "runs" / meta.parent.name / meta.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(meta, dst)
for name in ["operator_status.json", "profile_run.log"]:
    shutil.copy2(site / "runs/2026-10-30" / name, isolated / "runs/2026-10-30" / name)
shutil.copy2(site / "index.html", isolated / "index.html")
old = json.loads((live / "operator_status.json").read_text())
oldcompletion = json.loads((live / "completion_44.json").read_text())
assert oldcompletion["completed"] == 19
pairs = [
    ("MLAVarlenBwdOp", Path("/workspace/TileOPs-attention/.cache/mla-bwd-causal-bounds-20261101")),
    ("NSATopKVarlenFwdOp", Path("/tmp/attn-dsa-nsa-final-device6-20261101")),
]
for op, raw in pairs:
    subprocess.run(
        [
            sys.executable,
            str(site / ".publishing/publish_increment.py"),
            "--site-root",
            str(isolated),
            "--op",
            op,
            "--correctness-run",
            str(raw),
            "--benchmark-run",
            str(raw),
            "--date",
            date,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
prepared = isolated / "runs" / date
completion = json.loads((prepared / "completion_44.json").read_text())
record = json.loads((prepared / "operator_status.json").read_text())
assert completion["completed"] == 21 and len(record["operators"]) == 206
assert sum(len(o["benchmark"]["rows"]) for o in record["operators"]) == 1595
oldops = {o["op"]: o for o in old["operators"]}
selected = {x[0] for x in pairs}
assert all(o == oldops[o["op"]] for o in record["operators"] if o["op"] not in selected)
proofs = {}
for op, raw in pairs:
    entry = next(o for o in completion["operators"] if o["op"] == op)
    native = Path("evidence") / raw.name / "native-source"
    (prepared / native).mkdir(parents=True, exist_ok=True)
    source_hashes = {}
    if op == "MLAVarlenBwdOp":
        sources = [
            raw / "evidence/mla_dense_bwd.py",
            raw / "evidence/mla_varlen_bwd.py",
            raw / "native-correctness.sha256",
            raw / "native-benchmark.sha256",
            raw / "verified_pair.json",
        ]
        for p in sources[:2]:
            assert (
                p.read_bytes()
                == (
                    Path("/workspace/TileOPs-attention/src/tileops/musa/kernels/attention") / p.name
                ).read_bytes()
            )
        entry["code_provenance"]["source_unchanged_between_correctness_and_benchmark"] = True
    else:
        sources = [
            Path("/workspace/TileOPs-attention/src/tileops/_kernels/attention/nsa/topk_varlen.py"),
            Path("/workspace/TileOPs-attention/src/tileops/musa/kernels/attention/sparse.py"),
            Path("/workspace/TileOPs-attention/src/tileops/musa/kernels/attention/__init__.py"),
        ]
        expected = [("793fb8cd", "b499"), ("c030f708", "417a"), ("14cb6f2a", "59cf")]
        for p, (start, end) in zip(sources, expected, strict=False):
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            assert h.startswith(start) and h.endswith(end)
        entry["code_provenance"]["same_fresh_run_native_confirmation"] = (
            "Hubble confirmation supplied by main agent/user; native hashes independently recomputed before publication; no mathematical changes."
        )
    for p in sources:
        target = prepared / native / p.name
        shutil.copy2(p, target)
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        source_hashes[p.name] = h
        entry["raw_checksums_and_urls"]["native-source/" + p.name] = {
            "url": str(native / p.name),
            "sha256": h,
        }
    entry["code_provenance"]["native_source_sha256"] = source_hashes
    b = json.loads((raw / "benchmark/raw" / op / "result.json").read_text())
    if op == "MLAVarlenBwdOp":
        assert b["classification"]["status"] == "no_comparable_reference" and all(
            r["ratio"] is None for r in b["rows"]
        )
    else:
        assert b["classification"]["status"] == "meets_80" and all(
            r["ratio"] > 0 for r in b["rows"]
        )
    proofs[op] = {
        "correctness_counts": entry["correctness_counts"],
        "benchmark_counts": entry["benchmark_counts"],
        "classification": b["classification"],
        "native_sha256": source_hashes,
        "raw_directory": str(raw),
    }
    page = prepared / "completion_44.html"
    text = page.read_text()
    i = text.index("<details>", text.index('<tr id="' + op + '">'))
    text = (
        text[:i]
        + '<p><a href="'
        + str(native / sources[0].name)
        + '">已核验native源码与哈希（完整清单见JSON）</a></p>'
        + text[i:]
    )
    page.write_text(text)
(prepared / "completion_44.json").write_text(
    json.dumps(completion, ensure_ascii=False, indent=2) + "\n"
)
backup = site / ".backups" / ("atomic-pair-" + stamp)
backup.mkdir(parents=True)
shutil.copy2(site / "index.html", backup / "index.html")
auditpath = prepared / "publication_audit.json"
audit = json.loads(auditpath.read_text())
audit.update(
    backup=str(backup),
    atomic_batch={
        "previous_completed": 19,
        "completed": 21,
        "operators": 206,
        "previous_benchmark_rows": 1581,
        "benchmark_rows": 1595,
        "other_204_operator_records_unchanged": True,
        "new_pairs": proofs,
        "publication_method": "Linux renameat2(RENAME_EXCHANGE) of the prepared run; no intermediate 20/44 run is served",
    },
)
audit.pop("http_verification", None)
auditpath.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
# Both accepted pairs and their pages move into view in a single directory exchange.
libc = ctypes.CDLL(None, use_errno=True)
exchange = libc.renameat2
exchange.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
exchange.restype = ctypes.c_int
if exchange(-100, os.fsencode(prepared), -100, os.fsencode(live), 2) != 0:
    raise OSError(ctypes.get_errno(), "renameat2 atomic exchange failed")
prepared.rename(backup / date)
# The index was built against the fully prepared 21/44 state; replace it atomically too.
fd, tmp = tempfile.mkstemp(prefix=".index-21-", dir=site)
try:
    with os.fdopen(fd, "wb") as f:
        f.write((isolated / "index.html").read_bytes())
    os.replace(tmp, site / "index.html")
finally:
    if os.path.exists(tmp):
        os.unlink(tmp)
# The prepared copy now lives in the backup; the isolated staging tree is spent.
shutil.rmtree(isolated, ignore_errors=True)
print(
    json.dumps(
        {
            "completed_44": 21,
            "operators": 206,
            "benchmark_rows": 1595,
            "pairs": proofs,
            "backup": str(backup),
        },
        ensure_ascii=False,
        indent=2,
    )
)
