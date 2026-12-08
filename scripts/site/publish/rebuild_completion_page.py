"""Rebuild only completion_44.html from its canonical completion_44.json."""

import hashlib
import html
import json
import os
import tempfile
from collections import Counter
from pathlib import Path


def render(d):
    def esc(x):
        return html.escape(str(x), quote=True)

    ops = d["operators"]
    total = d["total"]
    count = sum(o["completed"] is True for o in ops)
    assert len(ops) == total == 44 and count == d["completed"]
    assert len({o["op"] for o in ops}) == total
    families = Counter(o["family"] for o in ops)
    done = Counter(o["family"] for o in ops if o["completed"])
    for f, v in d["by_family"].items():
        assert v == {"total": families[f], "completed": done[f]}
    title = f"三类严格配对完成{count}/{total}"
    parts = [
        '<!doctype html><html lang="zh"><head><meta charset="utf-8">',
        f"<title>{title} · {esc(d['result_date'])}</title>",
        "<style>body{font:14px sans-serif;margin:24px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px;vertical-align:top}td:last-child{overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{overflow-wrap:anywhere}</style></head><body>",
        f"<h1>{title}</h1>",
        f'<p>结果日期 {esc(d["result_date"])}；资格、计数和原因唯一来源：<a href="completion_44.json">completion_44.json</a>。quantization 不计入44。</p>',
        '<nav><a href="../../index.html">首页</a> · <a href="status.html">206 operator 状态与逐case benchmark明细</a> · <a href="publication_audit.json">发布审计</a></nav>',
        '<p id="family-summary">'
        + " · ".join(
            f"{esc(f)} {done[f]}/{families[f]}" for f in ["moe", "linear_attention", "attention"]
        )
        + "</p>",
        f'<p id="completion-summary">完成 {count}/{total}；未完成 {total - count}/{total}。below_80 不影响完成资格；partial 不计完成。历史失败、旧pending与原始raw保留在证据档案，不作为本页当前资格banner。</p>',
        '<table id="operator-qualifications"><thead><tr><th>family</th><th>operator</th><th>完成资格</th><th>correctness证据</th><th>benchmark证据</th><th>当前原因与原始证据</th></tr></thead><tbody>',
    ]
    for o in ops:
        name = o["op"]
        completed = o["completed"] is True
        # All qualification/status/reason fields come from this one operator entry.
        links = []
        for label, v in o.get("raw_checksums_and_urls", {}).items():
            if isinstance(v, dict) and v.get("url"):
                links.append(f'<a href="{esc(v["url"])}">{esc(label)}</a>')
        evidence = "<br>".join(links)
        metadata = json.dumps(o, ensure_ascii=False, indent=2)
        parts.append(
            f'<tr id="{esc(name)}" data-completed="{str(completed).lower()}"><td>{esc(o["family"])}</td><td>{esc(name)}</td><td>{"完成" if completed else "未完成"}</td><td>{esc(o.get("correctness_status", ""))}<br>{esc(json.dumps(o.get("correctness_counts"), ensure_ascii=False))}</td><td>{esc(o.get("benchmark_status", ""))}<br>{esc(json.dumps(o.get("benchmark_counts"), ensure_ascii=False))}<br>明细行数：{esc(o.get("benchmark_rows", 0))}；median ratio：{esc(o.get("median_ratio"))}</td><td><p>{esc(o.get("reason", ""))}</p>{evidence}<details><summary>完整资格与证据元数据（含补充范围、来源SHA）</summary><pre>{esc(metadata)}</pre></details><p><a href="status.html">打开逐case timing、ratio与NCR明细页</a></p></td></tr>'
        )
    parts.append("</tbody></table></body></html>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    import sys

    root = Path(
        sys.argv[1] if len(sys.argv) > 1 else "/workspace/TileOPs/dist/site/runs/2026-11-01"
    )
    source = root / "completion_44.json"
    data = source.read_bytes()
    page = render(json.loads(data))
    assert source.read_bytes() == data
    fd, tmp = tempfile.mkstemp(prefix=".completion_44-", suffix=".html", dir=root)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(page)
            f.flush()
            os.fsync(f.fileno())
        assert source.read_bytes() == data, (
            "Canonical source changed during rendering; retry snapshot."
        )
        os.replace(tmp, root / "completion_44.html")
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(
        json.dumps(
            {
                "completion_sha256": hashlib.sha256(data).hexdigest(),
                "html_sha256": hashlib.sha256(page.encode()).hexdigest(),
                "completed": json.loads(data)["completed"],
            }
        )
    )
