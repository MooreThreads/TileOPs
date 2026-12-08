"""Check that diff.md lists exactly the changed paths from the upstream commit."""

import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

REPORT = Path(__file__).resolve().with_name("diff.md")
HEADER = re.compile(r"\|\s*文件\s*\|\s*状态\s*\|\s*主要差异\s*\|")
SEPARATOR = re.compile(r"\|(?:\s*-{3,}\s*\|){3}")
STATUS = {"M": "修改", "D": "删除", "T": "类型变更"}
ROW = re.compile(r"\|\s*`([^`|]+)`\s*\|\s*(修改|删除|类型变更)\s*\|\s*(\S.*?)\s*\|")


def read_report(path: Path) -> tuple[str, dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    upstream = re.fullmatch(r"upstream: ([0-9a-f]{40}|[0-9a-f]{64})", next(iter(lines), ""))
    if upstream is None:
        raise ValueError("首行必须是 upstream: <完整提交哈希>")
    start = next((index + 1 for index, line in enumerate(lines) if HEADER.fullmatch(line)), None)
    if start is None:
        raise ValueError("缺少表头：| 文件 | 状态 | 主要差异 |")
    if not SEPARATOR.fullmatch(next(iter(lines[start : start + 1]), "")):
        raise ValueError("表头下一行必须是表格分隔行")

    listed = {}
    for line_no, line in enumerate(lines[start + 1 :], start + 2):
        if not line.strip():
            continue
        row = ROW.fullmatch(line)
        if row is None:
            raise ValueError(f"第 {line_no} 行不是有效的差异条目")
        filename, status, _description = row.groups()
        if filename in listed:
            raise ValueError(f"第 {line_no} 行重复列出：{filename}")
        listed[filename] = status
    return upstream[1], listed


def changed_paths(root: Path, upstream: str) -> dict[str, str]:
    """Compare upstream paths to the worktree, independent of the checkout's index."""
    with TemporaryDirectory(prefix="tileops-check-diff-") as scratch:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(scratch) / "index")}
        subprocess.run(
            ["git", "read-tree", "--no-sparse-checkout", f"{upstream}^{{commit}}"],
            cwd=root,
            env=env,
            capture_output=True,
            check=True,
        )
        result = subprocess.run(
            [
                "git",
                "diff",
                "--no-renames",
                "--name-status",
                "--diff-filter=DMT",
                "-z",
                upstream,
                "--",
            ],
            cwd=root,
            env=env,
            capture_output=True,
            check=True,
        )
    fields = os.fsdecode(result.stdout).split("\0")[:-1]
    return {
        filename: STATUS[status] for status, filename in zip(fields[::2], fields[1::2], strict=True)
    }


def main() -> int:
    try:
        upstream, listed = read_report(REPORT)
        actual = changed_paths(REPORT.parent.parent, upstream)
    except subprocess.CalledProcessError as exc:
        print(os.fsdecode(exc.stderr).strip(), file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"{REPORT.name}: {exc}", file=sys.stderr)
        return 2

    missing = actual.keys() - listed.keys()
    extra = listed.keys() - actual.keys()
    mismatched = {
        filename
        for filename in listed.keys() & actual.keys()
        if listed[filename] != actual[filename]
    }
    for filename in sorted(missing):
        print(f"漏列：{filename}（{actual[filename]}）", file=sys.stderr)
    for filename in sorted(extra):
        print(f"多列：{filename}", file=sys.stderr)
    for filename in sorted(mismatched):
        print(
            f"状态不符：{filename}（表中：{listed[filename]}；实际：{actual[filename]}）",
            file=sys.stderr,
        )
    if missing or extra or mismatched:
        return 1
    print(f"{REPORT.name} 与上游差异一致（{len(actual)} 个文件）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
