#!/usr/bin/env python3
"""Standalone 8-card test/benchmark runner and JSON report exporter."""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import textwrap
import time
import types
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, namedtuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
CARDS = tuple(range(8))
PARSER_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


DEPENDENCIES = {
    "tilelang": ("tilelang_musa", "tilelang"),
    "torch": ("torch",),
    "torch musa": ("torch_musa",),
    "fla": ("fla-core", "flash-linear-attention"),
    "flag_gems": ("flag_gems",),
    "triton": ("triton",),
}


def environment_snapshot() -> dict:
    versions = {}
    for name, distributions in DEPENDENCIES.items():
        versions[name] = "未安装"
        for distribution in distributions:
            try:
                versions[name] = importlib.metadata.version(distribution)
                break
            except importlib.metadata.PackageNotFoundError:
                pass
    return {"recorded_at": stamp(), "versions": versions}


def latest(kind: str) -> Path:
    runs = sorted(p for p in LOGS.glob(f"{kind}_*") if p.is_dir())
    if not runs:
        raise SystemExit(f"no {kind}_<timestamp> run under {LOGS}")
    return runs[-1]


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def command_env(card: int | None) -> dict[str, str]:
    env = os.environ.copy()
    env["MUSA_VISIBLE_DEVICES"] = str(card) if card is not None else ",".join(map(str, CARDS))
    env.setdefault("TILELANG_AUTO_TUNING_MAX_CPU_COUNT", "1")
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(HERE), str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    return env


def kill_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def discover(kind: str) -> list[Path]:
    root = ROOT / ("tests/ops" if kind == "test" else "benchmarks/ops")
    pattern = "test_*.py" if kind == "test" else "bench_*.py"
    return sorted(p for p in root.rglob(pattern) if p.is_file())


def normalize_reason(reason: str) -> str:
    raw = " ".join(reason.split())
    low = raw.lower()
    for aliases, canonical in (
        (("missing comparison baseline", "requires vllm"), "Requires vLLM"),
        (("requires multiple devices", "requires devices"), "Requires devices"),
        (("requires graph", "requires cuda graph"), "Requires CUDA graph"),
        (
            ("special test for h200", "requires special test for h200"),
            "Requires special test for H200",
        ),
        (("requires cooperative launch",), "Requires cooperative launch"),
    ):
        if low in aliases:
            return canonical
    if any(
        x in low
        for x in (
            "unsupported on musa",
            "unsupported configuration",
            "requires hopper",
            "requires h200",
            "requires cuda",
            "cuda required",
            "cuda-only",
        )
    ):
        return "unsupported on MUSA"
    if "requires fp8" in low:
        return "requires FP8 support"
    if "torchrun" in low or "distributed launch" in low:
        return "requires distributed launch"
    if "multiple devices" in low:
        return "requires multiple devices"
    if "cooperative launch" in low:
        return "requires cooperative launch"
    if "requires graph" in low:
        return "requires graph"
    if "corner case" in low:
        return "corner case mismatch on MUSA"
    if "out of memory" in low or low == "oom":
        return "OOM"
    return raw[:1].lower() + raw[1:] if raw else "unspecified"


def parse_junit(path: Path) -> dict:
    counts = Counter(dict.fromkeys(("passed", "skipped", "failed", "errors"), 0))
    reasons = Counter()
    failures = []
    if not path.exists():
        return {
            "tests": 0,
            "passed": 0,
            "skipped": 0,
            "failed": 0,
            "errors": 0,
            "skip_reasons": {},
            "failures": [],
        }
    for case in ET.parse(path).getroot().iter("testcase"):
        skip = case.find("skipped")
        failure = case.find("failure")
        error = case.find("error")
        if error is not None:
            counts["errors"] += 1
            failures.append(
                {"test": case.get("name", ""), "message": error.get("message") or error.text or ""}
            )
        elif failure is not None:
            counts["failed"] += 1
            failures.append(
                {
                    "test": case.get("name", ""),
                    "message": failure.get("message") or failure.text or "",
                }
            )
        elif skip is not None:
            counts["skipped"] += 1
            reasons[normalize_reason(skip.get("message") or skip.get("type") or "")] += 1
        else:
            counts["passed"] += 1
    counts["tests"] = sum(counts.values())
    return {**dict(counts), "skip_reasons": dict(reasons), "failures": failures}


def collect(files: list[Path], directory: Path, card: int = 0) -> list[dict]:
    rows = []
    for path in tqdm(files, desc="collect", unit="file", dynamic_ncols=True):
        relative = path.relative_to(ROOT).as_posix()
        log = directory / "collection" / (relative.replace("/", "__") + ".log")
        metadata = log.with_suffix(".json")
        env = command_env(card)
        env["REPORT_CASE_METADATA"] = str(metadata)
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "run_reports", "--collect-only", "-q", relative],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        output = (result.stdout or "") + (result.stderr or "")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(output)
        cases = [
            line.strip() for line in output.splitlines() if line.strip().startswith(relative + "::")
        ]
        rows.append(
            {
                "file": relative,
                "case_count": len(cases),
                "cases": cases,
                "collection_returncode": result.returncode,
                "collection_log": str(log.relative_to(directory)),
                "metadata": str(metadata.relative_to(directory)),
            }
        )
    return rows


def shards(files: list[dict]) -> dict[str, list[dict]]:
    result = {str(card): [] for card in CARDS}
    weights = Counter()
    for item in sorted(files, key=lambda x: (-x["case_count"], x["file"])):
        card = min(CARDS, key=lambda x: (weights[x], x))
        result[str(card)].append(item)
        weights[card] += max(1, item["case_count"])
    return result


def run_file(card: int, index: int, item: dict, directory: Path) -> dict:
    started = time.monotonic()
    relative = item["file"]
    stem = relative.removesuffix(".py").replace("/", "__")
    log = directory / "logs" / f"card{card}_{index:03d}_{stem}.log"
    junit = directory / "xml" / f"card{card}_{index:03d}_{stem}.xml"
    work = directory / "work" / f"card{card}_{index:03d}_{stem}"
    work.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    junit.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--continue-on-collection-errors",
                "--tb=short",
                str(ROOT / relative),
                f"--junitxml={junit}",
            ],
            cwd=work,
            env=command_env(card),
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=1800)
            status = "completed" if rc in (0, 1, 5) else "failed"
        except subprocess.TimeoutExpired:
            kill_group(proc)
            rc = 124
            status = "timeout"
            stream.write("\nTIMEOUT after 1800s\n")
    parsed = parse_junit(junit)
    if status == "completed" and parsed["tests"] != item["case_count"]:
        status = "incomplete"
    return {
        "file": relative,
        "card": card,
        "status": status,
        "returncode": rc,
        "seconds": round(time.monotonic() - started, 3),
        "expected_cases": item["case_count"],
        "log": str(log.relative_to(directory)),
        "junit": str(junit.relative_to(directory)),
        **parsed,
    }


def run_sweep(kind: str) -> None:
    directory = LOGS / f"{kind}_{stamp()}"
    environment = environment_snapshot()
    write_json(directory / "environment.json", environment)
    files = discover(kind)
    # Each collector owns a different device, just like execution workers.
    with ThreadPoolExecutor(max_workers=len(CARDS)) as pool:
        collected = [
            item
            for batch in pool.map(
                lambda card: collect(files[card :: len(CARDS)], directory, card), CARDS
            )
            for item in batch
        ]
    plan = shards(collected)
    write_json(
        directory / "manifest.json",
        {"kind": kind, "cards": list(CARDS), "files": collected, "shards": plan},
    )
    if any(x["collection_returncode"] != 0 for x in collected):
        raise RuntimeError(f"collection failed; see {directory}/collection")
    results = []
    # Submit the next file only when the same card's previous process has exited.
    pending = {card: iter(enumerate(plan[str(card)])) for card in CARDS}
    with (
        ThreadPoolExecutor(max_workers=len(CARDS)) as pool,
        tqdm(total=len(files), desc=kind, unit="file", dynamic_ncols=True) as progress,
    ):
        active = {}

        def submit(card):
            job = next(pending[card], None)
            if job is not None:
                index, item = job
                active[pool.submit(run_file, card, index, item, directory)] = card

        for card in CARDS:
            submit(card)
        while active:
            future = next(as_completed(active))
            card = active.pop(future)
            result = future.result()
            results.append(result)
            write_json(
                directory / "workers" / f"card{card}.json",
                {"card": card, "results": [x for x in results if x["card"] == card]},
            )
            progress.set_postfix_str(f"card={card} {Path(result['file']).name} {result['status']}")
            progress.update(1)
            submit(card)
    totals = Counter()
    reasons = Counter()
    for item in results:
        for key in ("tests", "passed", "skipped", "failed", "errors"):
            totals[key] += item[key]
        reasons.update(item["skip_reasons"])
    write_json(
        directory / "summary.json",
        {
            "kind": kind,
            "cards": list(CARDS),
            "files_discovered": len(files),
            "files_completed": sum(x["status"] == "completed" for x in results),
            "testcases": dict(totals),
            "skip_reason_counts": dict(reasons),
            "files": results,
        },
    )
    ingest_results(directory, collected, directory)


def production_ops() -> set[str]:
    """Identify production Op subclasses without importing torch or running code."""
    bases = {}
    for path in (ROOT / "src/tileops/ops").rglob("*.py"):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ClassDef):
                bases[node.name] = {
                    base.id if isinstance(base, ast.Name) else base.attr
                    for base in node.bases
                    if isinstance(base, (ast.Name, ast.Attribute))
                }
    names = {"Op"}
    while True:
        expanded = names | {name for name, parents in bases.items() if parents & names}
        if expanded == names:
            return {name for name in names if name != "Op" and not name.startswith("_")}
        names = expanded


UNKNOWN = object()
SourceFunction = namedtuple("SourceFunction", "node env")
ReturnValue = namedtuple("ReturnValue", "value")


@cache
def source_tree(filename):
    return ast.parse(Path(filename).read_text())


class CaseOps:
    """Resolve class references with collected parameters, never execute test code.

    Only Python containers and scalar expressions are evaluated. Tensor calls,
    fixtures and production methods are not run. Helpers in tests/workloads are
    followed as syntax with bound arguments; decorators and annotations are not
    evidence that a case exercises an Op.
    """

    def __init__(self, valid_ops):
        self.valid = valid_ops
        self.found = set()
        self.measured = set()
        self.evidence = defaultdict(set)
        self.subjects = set()
        self.sources = set()
        self.stack = []

    def note(self, value):
        if (isinstance(value, type) or inspect.isfunction(value)) and value.__module__.startswith(
            "tileops."
        ):
            self.subjects.add(f"{value.__module__}.{value.__qualname__}")
        if (
            isinstance(value, type)
            and value.__module__.startswith("tileops.")
            and value.__name__ in self.valid
            and not inspect.isabstract(value)
        ):
            self.found.add(value.__name__)
            self.evidence[value.__name__].add(self.stack[-1] if self.stack else "parameter")

    @staticmethod
    def module(name):
        # Function-local imports have not run at pytest collection time.
        if name and name.split(".")[0] in ("tileops", "tests", "benchmarks", "workloads"):
            return importlib.import_module(name)
        return sys.modules.get(name, UNKNOWN)

    def bind(self, target, value, env):
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            values = (
                value
                if isinstance(value, (tuple, list)) and len(value) == len(target.elts)
                else [UNKNOWN] * len(target.elts)
            )
            for node, part in zip(target.elts, values, strict=False):
                self.bind(node, part, env)

    def expression(self, node, env):
        if node is None:
            return UNKNOWN
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return env.get(node.id, UNKNOWN)
        if isinstance(node, ast.Lambda):
            return SourceFunction(node, env.copy())
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            return tuple(self.expression(x, env) for x in node.elts)
        if isinstance(node, ast.Dict):
            try:
                return {
                    self.expression(k, env): self.expression(v, env)
                    for k, v in zip(node.keys, node.values, strict=False)
                }
            except TypeError:
                return UNKNOWN
        if isinstance(node, ast.Attribute):
            value = self.expression(node.value, env)
            self.note(value)
            if isinstance(value, (types.ModuleType, type)):
                return getattr(value, node.attr, UNKNOWN)
            if isinstance(value, dict) and node.attr in ("get", "values", "keys", "items"):
                return getattr(value, node.attr)
            if isinstance(value, str) and node.attr in (
                "split",
                "rsplit",
                "lower",
                "upper",
                "removeprefix",
                "removesuffix",
            ):
                return getattr(value, node.attr)
            if isinstance(value, types.SimpleNamespace) or type(value).__module__.startswith(
                ("tests.", "benchmarks.", "workloads.")
            ):
                attr = inspect.getattr_static(value, node.attr, UNKNOWN)
                return attr.__get__(value, type(value)) if inspect.isfunction(attr) else attr
            return UNKNOWN
        if isinstance(node, ast.Subscript):
            value, index = self.expression(node.value, env), self.expression(node.slice, env)
            if isinstance(value, (tuple, list, dict, str)) and index is not UNKNOWN:
                try:
                    return value[index]
                except (KeyError, IndexError, TypeError):
                    pass
            return UNKNOWN
        if isinstance(node, ast.IfExp):
            condition = self.expression(node.test, env)
            if isinstance(condition, (bool, int)):
                return self.expression(node.body if condition else node.orelse, env)
            # Unknown selection cannot be collapsed to one arbitrary class.
            left, right = self.expression(node.body, env), self.expression(node.orelse, env)
            self.note(left)
            self.note(right)
            return left if left is right else UNKNOWN
        if isinstance(node, ast.Compare):
            values = [self.expression(x, env) for x in [node.left, *node.comparators]]
            for value in values:
                self.note(value)
            if len(values) == 2 and all(
                type(v) in (str, int, float, bool, type(None)) for v in values
            ):
                a, b = values
                if isinstance(node.ops[0], (ast.Eq, ast.Is)):
                    return a == b
                if isinstance(node.ops[0], (ast.NotEq, ast.IsNot)):
                    return a != b
            return UNKNOWN
        if isinstance(node, ast.UnaryOp):
            value = self.expression(node.operand, env)
            if type(value) in (int, float, bool):
                if isinstance(node.op, ast.Not):
                    return not value
                if isinstance(node.op, ast.USub):
                    return -value
            return UNKNOWN
        if isinstance(node, ast.Call):
            function = self.expression(node.func, env)
            args = [self.expression(x, env) for x in node.args]
            kwargs = {k.arg: self.expression(k.value, env) for k in node.keywords if k.arg}
            self.note(function)
            for value in [*args, *kwargs.values()]:
                self.note(value)
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in ("getattr", "hasattr")
                and len(args) >= 2
                and isinstance(args[0], (types.ModuleType, type))
                and isinstance(args[1], str)
            ):
                value = getattr(args[0], args[1], UNKNOWN)
                if node.func.id == "hasattr":
                    return value is not UNKNOWN
                self.note(value)
                return value
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "dir"
                and len(args) == 1
                and isinstance(args[0], (types.ModuleType, type))
            ):
                return tuple(dir(args[0]))
            if isinstance(node.func, ast.Name) and node.func.id == "dict" and not args:
                return kwargs
            if function is importlib.import_module and args and isinstance(args[0], str):
                return self.module(args[0])
            if (
                isinstance(function, types.BuiltinMethodType)
                and isinstance(function.__self__, (dict, str))
                and all(x is not UNKNOWN for x in args)
            ):
                return function(*args)
            if isinstance(function, type):
                if (
                    any(c.__name__ == "OpBenchmark" for c in function.__mro__)
                    and args
                    and isinstance(args[0], type)
                    and args[0].__name__ in self.valid
                ):
                    self.measured.add(args[0].__name__)
                return function  # Symbolic instance: retain its class, do not construct it.
            if isinstance(function, SourceFunction):
                local = function.env.copy()
                names = [arg.arg for arg in function.node.args.args]
                local.update(zip(names, args, strict=False))
                local.update(kwargs)
                value = (
                    self.expression(function.node.body, local)
                    if isinstance(function.node, ast.Lambda)
                    else self.block(function.node.body, local)
                )
                return value.value if isinstance(value, ReturnValue) else value
            if inspect.isfunction(function) or inspect.ismethod(function):
                return self.function(function, args, kwargs)
            return UNKNOWN
        # Visit operands for references, without executing arithmetic/tensor code.
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self.note(self.expression(child, env))
        return UNKNOWN

    def block(self, statements, env):
        returned = UNKNOWN
        for node in statements:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = self.expression(node.value, env)
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    self.bind(target, value, env)
            elif isinstance(node, ast.ImportFrom):
                module = self.module(node.module)
                for alias in node.names:
                    env[alias.asname or alias.name] = getattr(module, alias.name, UNKNOWN)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    env[alias.asname or alias.name.split(".")[0]] = self.module(
                        alias.name if alias.asname else alias.name.split(".")[0]
                    )
            elif isinstance(node, ast.If):
                condition = self.expression(node.test, env)
                if isinstance(condition, (bool, int)):
                    returned = self.block(node.body if condition else node.orelse, env)
                    if isinstance(returned, ReturnValue):
                        return returned
                else:
                    left, right = env.copy(), env.copy()
                    a, b = self.block(node.body, left), self.block(node.orelse, right)
                    for name in left.keys() | right.keys():
                        env[name] = left.get(name) if left.get(name) is right.get(name) else UNKNOWN
                    returned = a if a is b else UNKNOWN
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                values = self.expression(node.iter, env)
                if isinstance(values, dict):
                    values = tuple(values)
                if isinstance(
                    values, (tuple, list, type({}.items()), type({}.values()), type({}.keys()))
                ):
                    for value in values:
                        self.bind(node.target, value, env)
                        returned = self.block(node.body, env)
                        if isinstance(returned, ReturnValue):
                            return returned
                else:
                    self.bind(node.target, UNKNOWN, env)
                    self.block(node.body, env)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    self.expression(item.context_expr, env)
                self.block(node.body, env)
            elif isinstance(node, ast.Return):
                return ReturnValue(self.expression(node.value, env))
            elif isinstance(node, ast.ClassDef):
                bases = [self.expression(base, env) for base in node.bases]
                for base in bases:
                    self.note(base)
                env[node.name] = next(
                    (
                        base
                        for base in bases
                        if isinstance(base, type) and base.__name__ in self.valid
                    ),
                    UNKNOWN,
                )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                env[node.name] = SourceFunction(node, env.copy())
            elif isinstance(node, ast.Try):
                self.block(node.body, env)
                for handler in node.handlers:
                    self.block(handler.body, env.copy())
                self.block(node.finalbody, env)
            else:
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.expr):
                        self.note(self.expression(child, env))
        return returned

    def function(self, function, args=(), kwargs=None):
        function = inspect.unwrap(function)
        filename = inspect.getsourcefile(function)
        if (
            not filename
            or not Path(filename).is_relative_to(ROOT)
            or Path(filename).relative_to(ROOT).parts[0] not in ("tests", "benchmarks", "workloads")
        ):
            return UNKNOWN
        key = f"{Path(filename).relative_to(ROOT)}:{function.__qualname__}"
        self.sources.add(filename)
        if key in self.stack:
            return UNKNOWN
        try:
            if function.__name__ == "<lambda>":
                arguments = function.__code__.co_varnames[
                    : function.__code__.co_argcount + function.__code__.co_kwonlyargcount
                ]
                lambdas = [
                    x
                    for x in ast.walk(source_tree(filename))
                    if isinstance(x, ast.Lambda)
                    and x.lineno == function.__code__.co_firstlineno
                    and tuple(
                        a.arg for a in [*x.args.posonlyargs, *x.args.args, *x.args.kwonlyargs]
                    )
                    == arguments
                ]
                if len(lambdas) != 1:
                    raise ValueError(
                        f"cannot resolve lambda at {filename}:{function.__code__.co_firstlineno}"
                    )
                node = lambdas[0]
            else:
                node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    return UNKNOWN
            binding = inspect.signature(function).bind_partial(*args, **(kwargs or {}))
            binding.apply_defaults()
        except (OSError, TypeError, ValueError, SyntaxError) as error:
            raise ValueError(f"cannot resolve helper {key}: {error}") from error
        self.stack.append(key)
        try:
            env = {
                **function.__globals__,
                **inspect.getclosurevars(function).nonlocals,
                **binding.arguments,
            }
            if inspect.ismethod(function):
                env["self"] = function.__self__
            value = (
                self.expression(node.body, env)
                if isinstance(node, ast.Lambda)
                else self.block(node.body, env)
            )
            return value.value if isinstance(value, ReturnValue) else value
        finally:
            self.stack.pop()


def pytest_collection_modifyitems(items):
    destination = os.environ.get("REPORT_CASE_METADATA")
    if not destination:
        return
    valid_ops = production_ops()
    rows = {}
    sources = set()
    for item in items:
        resolver = CaseOps(valid_ops)
        params = dict(getattr(getattr(item, "callspec", None), "params", {}))
        fixtures = item._fixtureinfo.name2fixturedefs
        resolving = set()

        def fixture(name, fixtures=fixtures, resolving=resolving, params=params, resolver=resolver):
            definitions = fixtures.get(name)
            if name in resolving or not definitions:
                return params.get(name, UNKNOWN)
            definition = definitions[-1]
            if not definition.func.__module__.startswith(("tests.", "benchmarks.")):
                return params.get(name, UNKNOWN)
            resolving.add(name)
            values = {
                arg: types.SimpleNamespace(param=params.get(name, UNKNOWN))
                if arg == "request"
                else fixture(arg)
                for arg in definition.argnames
            }
            value = resolver.function(definition.func, kwargs=values)
            resolving.remove(name)
            return value

        for name in inspect.signature(item.obj).parameters:
            if name in fixtures:
                params[name] = fixture(name)
        resolver.function(item.obj, kwargs=params)
        sources.update(resolver.sources)
        rows[item.nodeid] = {
            "ops": sorted(resolver.found),
            "bench_ops": sorted(resolver.measured),
            "evidence": {op: sorted(v) for op, v in resolver.evidence.items()},
            "subjects": sorted(resolver.subjects),
        }
    write_json(
        Path(destination),
        {
            "schema": 1,
            "cases": rows,
            "parser_sha256": PARSER_HASH,
            "sources": {
                str(Path(p).relative_to(ROOT)): hashlib.sha256(Path(p).read_bytes()).hexdigest()
                for p in sources
            },
        },
    )


def ingest_results(directory: Path, collected: list[dict], metadata_directory: Path) -> None:
    """Join collected case identities to execution XML once; preserve every case."""
    summary = json.loads((directory / "summary.json").read_text())
    original = json.loads((directory / "manifest.json").read_text())["files"]
    expected_nodes = [nodeid for item in original for nodeid in item["cases"]]
    expected = set(expected_nodes)
    if len(expected) != len(expected_nodes):
        raise ValueError("duplicate nodeid in execution manifest")
    metadata = {}
    sources = {}
    parser_hashes = set()
    for item in collected:
        if item["collection_returncode"] != 0:
            raise ValueError(f"collection failed: {item['file']}")
        snapshot = json.loads((metadata_directory / item["metadata"]).read_text())
        parser_hashes.add(snapshot["parser_sha256"])
        for path, digest in snapshot["sources"].items():
            if path in sources and sources[path] != digest:
                raise ValueError(f"source changed during collection: {path}")
            sources[path] = digest
        batch = snapshot["cases"]
        if set(batch) & metadata.keys():
            raise ValueError("duplicate collected nodeid")
        metadata.update(batch)
    if len(parser_hashes) != 1:
        raise ValueError("collection mixed different parser versions")
    if set(metadata) != expected:
        raise ValueError(
            f"collection changed: missing={sorted(expected - metadata.keys())}, extra={sorted(metadata.keys() - expected)}"
        )
    valid = production_ops()
    rows = {}
    runtime_only = {}
    counts = Counter()
    for item in summary["files"]:
        if item["status"] != "completed" and not (
            item["status"] == "failed"
            and item["returncode"] == 1
            and item["tests"] == item["expected_cases"]
        ):
            raise ValueError(f"run incomplete: {item['file']} ({item['status']})")
        for case in ET.parse(directory / item["junit"]).getroot().iter("testcase"):
            nodeid = item["file"] + "::" + case.get("name", "")
            if nodeid not in metadata:
                module_name = item["file"].removesuffix(".py").replace("/", ".")
                class_name = case.get("classname", "").removeprefix(module_name + ".")
                nodeid = (
                    item["file"]
                    + "::"
                    + class_name.replace(".", "::")
                    + "::"
                    + case.get("name", "")
                )
                if nodeid not in metadata:
                    raise ValueError(f"XML case cannot be uniquely matched: {nodeid}")
            if nodeid in rows:
                raise ValueError(f"duplicate XML testcase: {nodeid}")
            props = {
                p.get("name"): p.get("value", "") for p in case.findall("./properties/property")
            }
            recorded = {
                p.get("value")
                for p in case.findall("./properties/property")
                if p.get("name") == "op"
            } & valid
            recorded.update(set(props.get("ops", "").split(",")) & valid)
            inferred = set(metadata[nodeid]["ops"])
            if recorded - inferred:
                runtime_only[nodeid] = sorted(recorded - inferred)
            if summary["kind"] == "bench":
                ops = recorded or set(metadata[nodeid]["bench_ops"]) or inferred
            else:
                ops = recorded | inferred
            skip = case.find("skipped")
            status = (
                "errors"
                if case.find("error") is not None
                else "failed"
                if case.find("failure") is not None
                else "skipped"
                if skip is not None
                else "passed"
            )
            counts[status] += 1
            tile = float(props.get("tileops_device_busy_ms", "nan"))
            refs = [
                float(v)
                for k, v in props.items()
                if k.endswith("_device_busy_ms")
                and not k.startswith("tileops")
                and k != "baseline_device_busy_ms"
                and math.isfinite(float(v))
                and float(v) > 0
                and props.get(k.removesuffix("_device_busy_ms") + "_timing")
                == props.get("tileops_timing")
            ]
            if summary["kind"] == "bench" and len(ops) > 1 and math.isfinite(tile):
                raise ValueError(f"cannot assign one timing to multiple Ops: {nodeid}")
            rows[nodeid] = {
                "case": nodeid,
                "ops": sorted(ops),
                "status": "failed" if status == "errors" else status,
                "reason": normalize_reason(skip.get("message", "")) if skip is not None else "",
                "speedup": min(refs) / tile
                if status == "passed" and refs and math.isfinite(tile) and tile > 0
                else None,
                "evidence": metadata[nodeid]["evidence"],
                "recorded_ops": sorted(recorded),
                "subjects": metadata[nodeid]["subjects"],
            }
    if set(rows) != expected:
        raise ValueError(f"missing execution cases: {sorted(expected - rows.keys())}")
    if any(
        counts[k] != summary["testcases"].get(k, 0)
        for k in ("passed", "skipped", "failed", "errors")
    ):
        raise ValueError("case outcomes disagree with execution summary")
    if runtime_only:
        raise ValueError(f"collector missed runtime Op identities: {runtime_only}")
    write_json(
        directory / "cases.json",
        {
            "schema": 1,
            "kind": summary["kind"],
            "cases": list(rows.values()),
            "sources": sources,
            "parser_sha256": next(iter(parser_hashes)),
            "audit": {
                "case_count": len(rows),
                "op_count": len({op for row in rows.values() for op in row["ops"]}),
                "unassigned": [k for k, v in rows.items() if not v["ops"]],
                "runtime_only": runtime_only,
            },
        },
    )


def op_rows(directory: Path) -> dict[str, list[dict]]:
    data = json.loads((directory / "cases.json").read_text())
    result = defaultdict(list)
    if len({x["case"] for x in data["cases"]}) != len(data["cases"]):
        raise ValueError("duplicate persisted cases")
    for case in data["cases"]:
        if len(set(case["ops"])) != len(case["ops"]):
            raise ValueError(f"duplicate Op attribution: {case['case']}")
        for op in case["ops"]:
            result[op].append(case)
    if (
        data["schema"] != 1
        or data["audit"]["case_count"] != len(data["cases"])
        or data["audit"]["op_count"] != len(result)
    ):
        raise ValueError("persisted case/Op totals do not match their records")
    return result


def is_test_passed(cases: list[dict]) -> bool:
    return bool(cases) and not any(
        x["status"] == "failed" or x["reason"] == "unsupported on MUSA" for x in cases
    )


def benchmark_status(cases: list[dict]) -> tuple[str, list[float]]:
    """Only missing baselines may be omitted; other skips/failures still fail the Op."""
    if not cases or any(
        x["status"] != "passed"
        and not (x["status"] == "skipped" and normalize_reason(x["reason"]) == "Requires vLLM")
        for x in cases
    ):
        return "failed", []
    speeds = [x["speedup"] for x in cases if x["status"] == "passed" and x["speedup"] is not None]
    if any(not math.isfinite(x) or x <= 0 for x in speeds):
        return "failed", []
    return ("passed" if speeds else "missing baseline"), speeds


def render_test_report() -> None:
    directory = latest("test")
    rows = op_rows(directory)
    categories = {"通过": [], "未通过": []}
    for op, cases in sorted(rows.items()):
        if op:
            categories["通过" if is_test_passed(cases) else "未通过"].append(op)
    lines = ["# Q3 测试报告", "", "| 分类 | Op 数量 |", "|---|---:|"]
    lines.extend(f"| {name} | {len(ops)} |" for name, ops in categories.items())
    lines += [f"| 总计 | {sum(map(len, categories.values()))} |", ""]
    for name, ops in categories.items():
        lines += [f"## {name}（{len(ops)} 个）", ""]
        lines.extend(f"- `{op}`" for op in ops)
        if not ops:
            lines.append("无。")
        lines.append("")
    (HERE / "test_report.md").write_text("\n".join(lines) + "\n")


def combine() -> None:
    test = json.loads((latest("test") / "summary.json").read_text())
    bench = json.loads((latest("bench") / "summary.json").read_text())
    test["run_dir"], bench["run_dir"] = str(latest("test")), str(latest("bench"))
    tests, benches = op_rows(latest("test")), op_rows(latest("bench"))
    labels = [
        "test 未通过",
        "test 通过，bench 通过，最小加速比 ≥ 1",
        "test 通过，bench 通过，最小加速比 ≥ 0.8（包含≥1）",
        "test 通过，bench 通过，最小加速比 < 0.8",
        "test 通过，bench 未通过",
        "test 通过，但 benchmark 无可用对照组",
        "test 通过，无 benchmark",
    ]
    categories = {label: [] for label in labels}
    if set(benches) - tests.keys():
        raise ValueError(
            f"benchmark Ops without test coverage: {sorted(set(benches) - tests.keys())}"
        )
    ops = sorted(tests)
    metrics = {}
    for op in ops:
        cases = tests.get(op, [])
        if not is_test_passed(cases):
            categories[labels[0]].append(op)
            continue
        bc = benches.get(op, [])
        if not bc:
            categories[labels[6]].append(op)
            continue
        status, speeds = benchmark_status(bc)
        if status == "failed":
            categories[labels[4]].append(op)
        elif status == "missing baseline":
            categories[labels[5]].append(op)
        else:
            minimum = min(speeds)
            metrics[op] = {
                "minimum": minimum,
                "maximum": max(speeds),
                "median": statistics.median(speeds),
                "geometric_mean": statistics.geometric_mean(speeds),
            }
            if minimum >= 1:
                categories[labels[1]].append(op)
            categories[labels[2] if minimum >= 0.8 else labels[3]].append(op)
    environment_file = latest("bench") / "environment.json"
    version_source = "benchmark 运行时记录"
    if not environment_file.exists():
        environment_file = LOGS / "environment.json"
        version_source = "当前环境快照；历史 benchmark 未记录运行时版本"
    environment = json.loads(environment_file.read_text()) if environment_file.exists() else {}
    lines = ["# Q3 测试与性能综合报告", "", "| 依赖 | 版本 |", "|---|---|"]
    lines.extend(
        f"| {name} | {environment.get('versions', {}).get(name, '未记录')} |"
        for name in DEPENDENCIES
    )
    lines += [
        "",
        f"版本采集：{environment.get('recorded_at', '未记录')}（{version_source}）。",
        "",
        "| 分类 | Op 数量 |",
        "|---|---:|",
    ]
    display_labels = labels[1:] + labels[:1]
    lines.extend(f"| {label} | {len(categories[label])} |" for label in display_labels)
    lines += [f"| 总计 | {len(ops)} |", ""]
    for label in display_labels:
        listed = categories[label]
        heading = label
        if label == labels[2]:
            listed = [op for op in listed if metrics[op]["minimum"] < 1]
            heading = "test 通过，bench 通过，0.8 ≤ 最小加速比 < 1"
        lines += [f"## {heading}（{len(listed)} 个）", ""]
        if label in labels[1:4] and listed:
            lines += [
                "| Op | 最小加速比 | 最大加速比 | 中位数 | 几何平均数 |",
                "|---|---:|---:|---:|---:|",
            ]
            for op in listed:
                values = " | ".join(
                    f"{metrics[op][key]:.4f}×"
                    for key in ("minimum", "maximum", "median", "geometric_mean")
                )
                lines.append(f"| `{op}` | {values} |")
        else:
            lines.extend(f"- `{op}`" for op in listed)
        if not listed:
            lines.append("无。")
        lines.append("")
    write_json(
        LOGS / ("report_" + stamp()) / "summary.json",
        {
            "test_run": test["run_dir"],
            "bench_run": bench["run_dir"],
            "environment": environment,
            "environment_source": version_source,
            "categories": dict(categories),
            "speedups": metrics,
        },
    )
    (HERE / "report.md").write_text("\n".join(lines).rstrip() + "\n")


def test_parser_attribution():
    """CPU-only regression checks; pytest can run this same standalone file."""

    def forbidden(*args, **kwargs):
        raise AssertionError("the parser executed a constructor")

    left = type("LeftOp", (), {"__module__": "tileops.test", "__init__": forbidden})
    right = type("RightOp", (), {"__module__": "tileops.test", "__init__": forbidden})
    module = types.ModuleType("tileops.test")
    module.LeftOp, module.RightOp = left, right
    samples = [
        ("selected()", {"selected": right}, {"RightOp"}),
        ("alias.LeftOp()", {"alias": module}, {"LeftOp"}),
        ("getattr(alias, name)()", {"alias": module, "name": "RightOp"}, {"RightOp"}),
        ("table = {1: LeftOp, 2: RightOp}\ntable[rank]()", {"rank": 2}, {"RightOp"}),
        ("chosen = LeftOp if flag else RightOp\nchosen()", {"flag": False}, {"RightOp"}),
        (
            "for flag in (False, True):\n    (LeftOp if flag else RightOp)()",
            {},
            {"LeftOp", "RightOp"},
        ),
        (
            "def make(flag):\n    if flag:\n        return LeftOp()\n    return RightOp()\nmake(True)",
            {},
            {"LeftOp"},
        ),
        ("def unused():\n    RightOp()\nLeftOp()", {}, {"LeftOp"}),
        ("make = lambda: LeftOp()\nmake()", {}, {"LeftOp"}),
    ]
    for source, params, expected in samples:
        resolver = CaseOps({"LeftOp", "RightOp"})
        resolver.block(ast.parse(source).body, {"LeftOp": left, "RightOp": right, **params})
        assert resolver.found == expected, (source, resolver.found, expected)
    resolver = CaseOps({"LeftOp"})
    resolver.note(type("LeftKernel", (), {"__module__": "tileops.kernels"}))
    assert not resolver.found
    import abc

    abstract = abc.ABCMeta(
        "LeftOp", (), {"__module__": "tileops.test", "forward": abc.abstractmethod(forbidden)}
    )
    resolver.note(abstract)
    assert not resolver.found


def test_parser_reports(tmp_path, monkeypatch):
    """Reporting reads JSON only, with equal totals and disjoint detail lists."""

    def forbidden(*args, **kwargs):
        raise AssertionError("a report tried to collect or execute tests")

    module = sys.modules[__name__]
    monkeypatch.setattr(module, "HERE", tmp_path)
    monkeypatch.setattr(module, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(module, "collect", forbidden)
    monkeypatch.setattr(module, "run_sweep", forbidden)
    monkeypatch.setattr(module, "production_ops", forbidden)
    names = ["FastOp", "MidOp", "SlowOp", "MissingOp", "UnsupportedOp", "GraphOp", "NoBaselineOp"]
    for kind in ("test", "bench"):
        directory = LOGS / f"{kind}_20260101T000000Z"
        cases = []
        for op, speed in zip(names, [1.0, 0.8, 0.7, None, 1.2, 0.9, None], strict=False):
            if kind == "bench" and op == "MissingOp":
                continue
            reason = (
                "unsupported on MUSA"
                if op == "UnsupportedOp"
                else "requires graph"
                if kind == "test" and op == "GraphOp"
                else ""
            )
            cases.append(
                {
                    "case": f"{op}::case",
                    "ops": [op],
                    "status": "skipped" if reason else "passed",
                    "reason": reason,
                    "speedup": speed,
                }
            )
        if kind == "bench":
            cases.append(
                {
                    "case": "MidOp::missing_baseline",
                    "ops": ["MidOp"],
                    "status": "skipped",
                    "reason": "missing comparison baseline",
                    "speedup": None,
                }
            )
            write_json(
                directory / "environment.json",
                {"recorded_at": "fixture", "versions": {"torch": "fixture-version"}},
            )
        write_json(
            directory / "cases.json",
            {
                "schema": 1,
                "cases": cases,
                "audit": {
                    "case_count": len(cases),
                    "op_count": len({op for case in cases for op in case["ops"]}),
                },
            },
        )
        write_json(directory / "summary.json", {"kind": kind})
    render_test_report()
    combine()
    test_md, combined_md = (HERE / "test_report.md").read_text(), (HERE / "report.md").read_text()
    assert "| 通过 | 6 |" in test_md and "| 未通过 | 1 |" in test_md
    assert "| 总计 | 7 |" in test_md and "| 总计 | 7 |" in combined_md
    assert "| test 通过，但 benchmark 无可用对照组 | 1 |" in combined_md
    assert "| test 通过，无 benchmark | 1 |" in combined_md
    assert "| test 通过，bench 未通过 | 0 |" in combined_md
    assert "## test 通过，无 benchmark（1 个）\n\n- `MissingOp`" in combined_md
    assert "| torch | fixture-version |" in combined_md
    assert "最小加速比 ≥ 0.8（包含≥1） | 3 |" in combined_md
    assert "0.8 ≤ 最小加速比 < 1（2 个）" in combined_md
    for op in names:
        assert test_md.count(f"`{op}`") == 1
        assert combined_md.count(f"`{op}`") == 1
    assert not (HERE / "bench_report.md").exists()


def test_benchmark_missing_baselines():
    for reason in ("requires graph", "Requires CUDA graph"):
        assert normalize_reason(reason) == "Requires CUDA graph"
    assert normalize_reason("Requires special test for H200") == "Requires special test for H200"
    assert normalize_reason("Requires devices") == "Requires devices"
    assert normalize_reason("Requires cooperative launch") == "Requires cooperative launch"
    assert normalize_reason("Requires vLLM") == "Requires vLLM"
    passed = {"status": "passed", "reason": "", "speedup": 0.9}
    missing = {"status": "skipped", "reason": "missing comparison baseline", "speedup": None}
    unmeasured = {**passed, "speedup": None}
    assert benchmark_status([passed, missing, unmeasured]) == ("passed", [0.9])
    assert benchmark_status([missing, unmeasured]) == ("missing baseline", [])
    assert benchmark_status([]) == ("failed", [])
    for reason in ("unsupported on MUSA", "requires graph", "OOM"):
        assert benchmark_status([passed, {**missing, "reason": reason}]) == ("failed", [])
    assert benchmark_status([missing, {**passed, "status": "failed"}]) == ("failed", [])
    assert benchmark_status([{**passed, "speedup": float("nan")}]) == ("failed", [])


def test_parser_rejects_incomplete_results(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(sys.modules[__name__], "production_ops", lambda: {"ExampleOp"})
    filename = "tests/ops/test_example.py"
    nodeid = filename + "::TestExample::test_call"
    metadata = {
        "schema": 1,
        "parser_sha256": "fixture",
        "sources": {},
        "cases": {nodeid: {"ops": ["ExampleOp"], "bench_ops": [], "evidence": {}, "subjects": []}},
    }
    write_json(tmp_path / "metadata.json", metadata)
    write_json(tmp_path / "manifest.json", {"files": [{"cases": [nodeid]}]})
    write_json(
        tmp_path / "summary.json",
        {
            "kind": "test",
            "testcases": {"failed": 1},
            "files": [
                {
                    "file": filename,
                    "junit": "result.xml",
                    "status": "failed",
                    "returncode": 1,
                    "tests": 1,
                    "expected_cases": 1,
                }
            ],
        },
    )
    case = '<testcase classname="tests.ops.test_example.TestExample" name="test_call"><properties><property name="op" value="ExampleOp"/></properties><failure message="mismatch"/></testcase>'
    xml = tmp_path / "result.xml"
    collected = [{"file": filename, "collection_returncode": 0, "metadata": "metadata.json"}]
    xml.write_text(f"<testsuite>{case}</testsuite>")
    ingest_results(tmp_path, collected, tmp_path)
    assert not is_test_passed(op_rows(tmp_path)["ExampleOp"])
    xml.write_text(f"<testsuite>{case}{case}</testsuite>")
    with pytest.raises(ValueError, match="duplicate XML"):
        ingest_results(tmp_path, collected, tmp_path)
    xml.write_text("<testsuite/>")
    with pytest.raises(ValueError, match="missing execution"):
        ingest_results(tmp_path, collected, tmp_path)
    metadata["cases"] = {}
    write_json(tmp_path / "metadata.json", metadata)
    with pytest.raises(ValueError, match="collection changed"):
        ingest_results(tmp_path, collected, tmp_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--test", action="store_true")
    group.add_argument("--bench", action="store_true")
    group.add_argument("--test-report", action="store_true")
    group.add_argument("--report", action="store_true")
    args = parser.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    if args.test:
        run_sweep("test")
    elif args.bench:
        run_sweep("bench")
    elif args.test_report:
        render_test_report()
    else:
        combine()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
