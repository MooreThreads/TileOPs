#!/usr/bin/env python3
"""Collect serialized pytest cases for one file in an isolated process."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from collections import defaultdict
from pathlib import Path

import pytest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--file", required=True)
    parser.add_argument("--marker", default="smoke")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    os.chdir(root)

    spec = importlib.util.spec_from_file_location(
        "support_report", root / "scripts" / "musa_ops_support_report.py"
    )
    support = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(support)
    manifest = support.load_manifest()
    manifest_names = set(manifest)
    source_ops: dict[str, set[str]] = defaultdict(set)
    for op_name, entry in manifest.items():
        source_test = (entry.get("source") or {}).get("test")
        if source_test:
            source_ops[str(source_test)].add(op_name)
    function_ops_by_file = support._ast_function_ops(root, manifest_names)
    collector = support._CaseCollector(args.marker or None)
    rc = pytest.main(
        ["--collect-only", "-q", "-p", "no:cacheprovider", args.file],
        plugins=[collector],
    )
    cases = []
    for item in collector.items:
        relpath = support._case_relpath(root, item)
        callspec = getattr(item, "callspec", None)
        params = {}
        if callspec is not None:
            params = {
                str(key): support._serialize_param(value) for key, value in callspec.params.items()
            }
        cases.append(
            {
                "file": Path(item.path).resolve().relative_to(root).as_posix(),
                "function": support._case_function_name(item),
                "nodeid": item.nodeid,
                "params": params,
                "ops": sorted(
                    support._infer_case_ops(
                        item=item,
                        relpath=relpath,
                        source_ops=source_ops,
                        function_ops_by_file=function_ops_by_file,
                        manifest_names=manifest_names,
                    )
                ),
                "skip_marked": item.get_closest_marker("skip") is not None,
            }
        )
    print("__TILEOPS_CASES_JSON__" + json.dumps({"rc": int(rc), "cases": cases}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
