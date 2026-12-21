"""Evaluate operators on MUSA devices and store their case results."""

from __future__ import annotations

import argparse
import contextlib
import datetime
import functools
import importlib.util
import json
import math
import os
import queue
import random
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PLUGIN = "musa_dev.build_site.evaluate"
DEFAULT_ROOT = Path.home() / ".tileops"
DEFAULT_MAPPING = DEFAULT_ROOT / "collect.json"
DEFAULT_TIMEOUT_PER_CASE = 30
MUSA_KERNELS = Path("src/tileops/musa/kernels")
COMPARISON_SOURCE_COMMIT = "TILEOPS_COMPARISON_SOURCE_COMMIT"
_EVENTS = []
_METADATA = {}
_EVENTS_PATH = "TILEOPS_EVALUATE_EVENTS_JSONL"


def pytest_addoption(parser):
    if os.environ.get("TILEOPS_EVALUATE_OPERATOR") == "FFTC2CFwdOp":
        from musa_dev.build_site.mufft_compat import initialize_before_torch

        initialize_before_torch()


def write_event(payload):
    if path := os.environ.get(_EVENTS_PATH):
        with Path(path).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, default=str) + "\n")
        return True
    return False


def record_event(event):
    if not write_event({"event": event}):
        _EVENTS.append(event)


def _defer_sparse_metadata():
    from tileops.manifest import _workload

    original_generator = _workload.GENERATORS["causal_topk_indices"]
    original_within = _workload._within
    original_in_range = _workload.PREDICATES["in_range"]

    class DeferredIndices:
        def __init__(self, rng, batch, query_len, groups, topk, key_len, start, stride):
            self.arguments = (batch, query_len, groups, topk, key_len, start, stride)
            self.state = rng.getstate()
            self.values = None

        def materialize(self):
            if self.values is None:
                rng = random.Random()
                rng.setstate(self.state)
                self.values = original_generator(rng, *self.arguments)
            return self.values

        def __len__(self):
            return self.arguments[0]

        def __getitem__(self, index):
            return self.materialize()[index]

    def generate(rng, batch, query_len, groups, topk, key_len, start, stride):
        extents = (batch, query_len, groups, topk, key_len, stride)
        if any(not isinstance(value, int) or value < 1 for value in extents) or (
            not isinstance(start, int) or start < 0
        ):
            return original_generator(rng, batch, query_len, groups, topk, key_len, start, stride)
        return DeferredIndices(rng, batch, query_len, groups, topk, key_len, start, stride)

    def within(values, bound):
        if isinstance(values, DeferredIndices):
            if values.arguments[4] < bound:
                return True
            values = values.materialize()
        return original_within(values, bound)

    def in_range(values, lower, upper):
        if isinstance(values, DeferredIndices):
            if lower <= 0 and values.arguments[4] < upper:
                return True
            values = values.materialize()
        return original_in_range(values, lower, upper)

    _workload.GENERATORS["causal_topk_indices"] = generate
    _workload._within = within
    _workload.PREDICATES["in_range"] = in_range


def pytest_configure(config):
    import torch

    if os.environ.get("TILEOPS_EVALUATE_OPERATOR") == "FusedMoESharedExpertFwdOp":
        from tileops.musa.compat import torch_compat

        torch_compat.clone_large_contiguous_3d_dtype_half()
        torch_compat.cat_dim_neg2_dtype_bfloat16_large()

    _METADATA.update(
        {
            "device_name": torch.musa.get_device_name(0),
            "device_arch": ".".join(map(str, torch.musa.get_device_capability(0))),
            "musa_version": getattr(torch.version, "musa", None),
            "torch_version": torch.__version__,
        }
    )
    with contextlib.suppress(ModuleNotFoundError):
        import triton

        _METADATA["triton_version"] = triton.__version__
    write_event({"metadata": _METADATA})
    _defer_sparse_metadata()


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_collection_modifyitems(config, items):
    from musa_dev.build_site.case_markers import enable_portable_tests

    enable_portable_tests(config, items)
    selection = os.environ.get("TILEOPS_EVALUATE_SELECTION_JSON")
    if not selection:
        yield
        return
    selected = set(json.loads(selection))
    collected = {item.nodeid: item for item in items}
    yield
    missing = selected - collected.keys()
    if missing:
        raise pytest.UsageError("mapped cases not collected:\n" + "\n".join(sorted(missing)))
    kept = [item for item in items if item.nodeid in selected]
    for nodeid in sorted(selected - {item.nodeid for item in kept}):
        if nodeid.startswith("tests/ops/") and collected[nodeid].get_closest_marker("cuda_only"):
            record_event(
                {
                    "case_id": nodeid,
                    "phase": "collection",
                    "outcome": "deselected",
                    "reason": "cuda_only: removed from the MUSA test collection",
                }
            )
    deselected = [item for item in items if item.nodeid not in selected]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = kept


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    if item.nodeid.startswith("tests/ops/test_relu_index_scores.py::"):
        from tileops.musa.fallback.relu_index_scores import install as install_reference

        with pytest.MonkeyPatch.context() as patch:
            install_reference(patch)
            yield
        return

    if not item.nodeid.startswith("benchmarks/ops/"):
        yield
        return

    from tileops.musa.fallback import install

    with pytest.MonkeyPatch.context() as patch:
        install(item.module, patch)
        yield


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    status = report.outcome
    if report.failed and call.excinfo is not None:
        message = str(call.excinfo.value)
        if message.startswith("Timeout (>") and message.endswith(" from pytest-timeout."):
            status = "timeout"
    event = {
        "case_id": item.nodeid,
        "phase": report.when,
        "outcome": status,
        "reason": str(report.longrepr) if report.outcome != "passed" else None,
        "duration_seconds": report.duration,
        "properties": list(report.user_properties),
    }
    record_event(event)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_sessionfinish(session, exitstatus):
    from benchmarks.report import BenchmarkReport

    original_dump = BenchmarkReport.__dict__["dump"]

    def discard_report(*args, **kwargs):
        return None

    BenchmarkReport.dump = staticmethod(discard_report)
    try:
        yield
    finally:
        BenchmarkReport.dump = original_dump
    print(
        "TILEOPS_EVALUATE_RESULT="
        + json.dumps({"events": _EVENTS, "metadata": _METADATA}, default=str),
        flush=True,
    )


def now():
    return datetime.datetime.now(datetime.UTC).isoformat()


def evaluation_commit():
    if source_commit := os.environ.get(COMPARISON_SOURCE_COMMIT):
        return source_commit
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()[:6]
    dirty = subprocess.check_output(
        ["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal"],
        cwd=ROOT,
        text=True,
    ).strip()
    return commit + ("*" if dirty else "")


def execute(command, env, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None, ""
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        output, _ = process.communicate(timeout=remaining)
        return process.returncode, output
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        if isinstance(exc, KeyboardInterrupt):
            raise
        return None, output


def read_events(output, stream_path=None):
    events = {}
    streamed = stream_path is not None and stream_path.is_file()
    if streamed:
        records = []
        metadata = {}
        with stream_path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                payload = json.loads(line)
                if "event" in payload:
                    records.append(payload["event"])
                else:
                    metadata.update(payload["metadata"])
    else:
        marker = "TILEOPS_EVALUATE_RESULT="
        position = output.find(marker)
        if position < 0:
            return [], {}
        data, _ = json.JSONDecoder().raw_decode(output[position + len(marker) :])
        records, metadata = data.get("events", []), data.get("metadata", {})
    for event in records:
        case = events.setdefault(event["case_id"], {"phases": {}, "properties": {}})
        case["phases"][event["phase"]] = event
        case["properties"].update(event.get("properties", []))
    results = []
    for case_id, case in events.items():
        phases = case["phases"]
        if streamed and not ("teardown" in phases or "collection" in phases):
            continue
        failed = next((phase for phase in phases.values() if phase["outcome"] == "failed"), None)
        timeout = next((phase for phase in phases.values() if phase["outcome"] == "timeout"), None)
        skipped = next((phase for phase in phases.values() if phase["outcome"] == "skipped"), None)
        terminal = failed or timeout or skipped or phases.get("call") or phases.get("collection")
        if terminal is None:
            continue
        results.append(
            {
                "case_id": case_id,
                "status": terminal["outcome"],
                "reason": terminal.get("reason"),
                "duration_seconds": phases.get("call", {}).get("duration_seconds"),
                "properties": case["properties"],
            }
        )
    return results, metadata


def bench_cases(events):
    def no_ratio(props, key):
        return str(props.get(key, "")).lower() in ("true", "1")

    result = []
    for case in events:
        props = case.pop("properties")
        case["properties"] = props
        try:
            case["inputs"] = json.loads(props.get("tileops_inputs", "null"))
        except (TypeError, json.JSONDecodeError):
            case["inputs"] = None
        baselines = []
        for key in props:
            if not key.endswith("_device_busy_ms"):
                continue
            name = key.removesuffix("_device_busy_ms")
            if name == "baseline" and props.get("baseline_tag") not in (None, "baseline"):
                continue

            def number(value):
                try:
                    return float(value) if value is not None else None
                except (ValueError, TypeError):
                    return None

            baselines.append(
                {
                    "name": name,
                    "reason": (
                        props.get("baseline_reason")
                        if name == "tileops" and props.get("baseline_status")
                        else (
                            props.get(f"{name}_unverified")
                            or props.get("tileops_unverified")
                            or "benchmark marked comparison as unavailable"
                            if name != "tileops"
                            and (
                                no_ratio(props, f"{name}_no_ratio")
                                or no_ratio(props, "tileops_no_ratio")
                            )
                            else None
                        )
                    ),
                    "device_busy_ms": number(props[key]),
                    "latency_ms": number(props.get(f"{name}_latency_ms")),
                    "timing_method": props.get(f"{name}_timing"),
                }
            )
        case["baselines"] = baselines
        result.append(case)
    return result


def store(record, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_mapping(input_json, operator=None):
    try:
        data = json.loads(input_json.read_text(encoding="utf-8"))
        operators = data["ops"]
        if not isinstance(operators, dict):
            raise ValueError("ops must be an object")
        if operator is None:
            return operators
        return validate_mapping(operators[operator])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"invalid case mapping: {exc}") from exc


def validate_mapping(mapping):
    if not isinstance(mapping, dict) or not all(
        isinstance(mapping.get(kind), list) and all(isinstance(case, str) for case in mapping[kind])
        for kind in ("test", "bench")
    ):
        raise ValueError("test and bench must be lists of nodeids")
    return mapping


def clear_results(input_json, output_dir):
    operators = load_mapping(input_json)
    for operator, mapping in operators.items():
        if not operator.isidentifier():
            raise ValueError(f"operator must be a Python class name: {operator!r}")
        validate_mapping(mapping)
        if not (mapping["test"] or mapping["bench"]):
            raise ValueError(f"no mapped cases for {operator}")
    cleared_at = now()
    for operator, mapping in operators.items():
        record = {"id": str(uuid.uuid4()), "operator": operator, "cleared_at": cleared_at}
        for phase in ("test", "bench"):
            record[f"{phase}_cases"] = [
                {"case_id": case, "status": "failed"} for case in mapping[phase]
            ]
        store(record, output_dir / f"{operator}.json")
    print(f"Cleared {len(operators)} operator results in {output_dir}")


@functools.cache
def result_reporting():
    spec = importlib.util.spec_from_file_location(
        "tileops_evaluation_results", Path(__file__).with_name("build_site.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def previous_bench_requires_isolation(output):
    if not output.is_file():
        return False
    previous = json.loads(output.read_text(encoding="utf-8"))
    interrupted = any(
        (error.startswith("bench:") and "timeout" in error)
        or error.startswith("bench: pytest exit -")
        for error in previous.get("errors", ())
    )
    return interrupted or any(
        case["status"] == "failed" and "OutOfMemoryError" in (case.get("reason") or "")
        for case in previous.get("bench_cases", ())
    )


def run_case_selection(nodeids, env, deadline, output_dir, operator, *, fail_fast=False):
    env["TILEOPS_EVALUATE_SELECTION_JSON"] = json.dumps(nodeids)
    files = list(dict.fromkeys(nodeid.split("::", 1)[0] for nodeid in nodeids))
    with tempfile.TemporaryDirectory(prefix=f".{operator}-", dir=output_dir) as stage:
        stream_path = Path(stage).resolve() / "events.jsonl"
        env[_EVENTS_PATH] = str(stream_path)
        rc, output_text = execute(
            [
                sys.executable,
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "-p",
                PLUGIN,
                "--tileops-device=musa",
                *(["-x"] if fail_fast else []),
                *files,
            ],
            env,
            deadline,
        )
        cases, metadata = read_events(output_text, stream_path)
        if rc is not None and rc < 0:
            print(output_text.rstrip(), file=sys.stderr)
        return rc, cases, metadata


def evaluate_operator(
    operator, device, mapping, output_dir, timeout, *, isolate_bench=None, fail_fast=False
):
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{operator}.json"
    if isolate_bench is None:
        isolate_bench = previous_bench_requires_isolation(output)
    deadline = time.monotonic() + timeout
    record = {
        "id": str(uuid.uuid4()),
        "operator": operator,
        "commit": evaluation_commit(),
        "tested_at": now(),
        "test_cases": [],
        "bench_cases": [],
    }
    env = os.environ.copy()
    if env.pop("PYTEST_ADDOPTS", None):
        print("ignoring PYTEST_ADDOPTS to evaluate all mapped cases", file=sys.stderr)
    if env.pop("TILEOPS_COLLECT_ONLY", None):
        print("ignoring TILEOPS_COLLECT_ONLY during evaluation", file=sys.stderr)
    env.update(
        {
            "MUSA_VISIBLE_DEVICES": str(device),
            "TILEOPS_BACKEND": "musa",
            "TILEOPS_TARGET": "musa",
            "TILEOPS_EVALUATE_OPERATOR": operator,
            "PYTHONPATH": os.pathsep.join(
                [str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")]
            ),
        }
    )
    interrupted = False
    errors = []
    try:
        for kind in ("test", "bench"):
            nodeids = mapping[kind]
            if not nodeids:
                errors.append(f"{kind}: no cases mapped for {operator}")
                continue
            if time.monotonic() >= deadline:
                errors.append("total timeout")
                break
            record[f"{kind}_started_at"] = now()
            print(f"{kind}: {operator} on MUSA {device}", flush=True)
            isolated = kind == "bench" and isolate_bench
            selections = ((nodeid,) for nodeid in nodeids) if isolated else (nodeids,)
            if isolated:
                print("bench: using one process per case", flush=True)
                per_case = timeout / (len(mapping["test"]) + len(mapping["bench"]))
            cases = []
            errors_before_phase = len(errors)
            try:
                for selection in selections:
                    if time.monotonic() >= deadline:
                        errors.append(f"{kind}: total timeout")
                        break
                    limit = min(deadline, time.monotonic() + per_case) if isolated else deadline
                    rc, batch, metadata = run_case_selection(
                        selection, env, limit, output_dir, operator, fail_fast=fail_fast
                    )
                    record.update(metadata)
                    cases.extend(batch)
                    if rc is None and isolated:
                        if not batch:
                            cases.append(
                                {
                                    "case_id": selection[0],
                                    "status": "timeout",
                                    "reason": f"isolated benchmark exceeded {per_case:g} seconds",
                                    "duration_seconds": None,
                                    "properties": {},
                                }
                            )
                        error = "bench: case timeout"
                    elif rc is None:
                        errors.append(f"{kind}: total timeout")
                        break
                    elif (
                        kind == "test"
                        and rc == pytest.ExitCode.NO_TESTS_COLLECTED
                        and {case["case_id"] for case in batch if case["status"] == "deselected"}
                        == set(selection)
                    ):
                        continue
                    elif rc != 0:
                        if isolated and rc < 0 and not batch:
                            cases.append(
                                {
                                    "case_id": selection[0],
                                    "status": "failed",
                                    "reason": f"benchmark process terminated by {signal.Signals(-rc).name}",
                                    "duration_seconds": None,
                                    "properties": {},
                                }
                            )
                        if any(case["status"] == "timeout" for case in batch) and not any(
                            case["status"] == "failed" for case in batch
                        ):
                            error = f"{kind}: case timeout"
                        else:
                            error = f"{kind}: pytest exit {rc}"
                    elif not batch:
                        error = f"{kind}: no case results recorded"
                    else:
                        continue
                    if error not in errors:
                        errors.append(error)
                    if fail_fast:
                        break
            finally:
                record[f"{kind}_finished_at"] = now()
                record[f"{kind}_cases"] = bench_cases(cases) if kind == "bench" else cases
            if f"{kind}: total timeout" in errors or (
                fail_fast and len(errors) > errors_before_phase
            ):
                break
    except KeyboardInterrupt:
        interrupted = True
    except RuntimeError as exc:
        if not errors:
            errors.append(str(exc))
    record["errors"] = errors
    store(record, output)
    print(f"evaluation {record['id']} stored in {output}", flush=True)
    for error in errors:
        print(error, file=sys.stderr)
    return 130 if interrupted else 1 if errors else 0


def parse_devices(value):
    devices = []
    for part in value.split(","):
        try:
            device = int(part.strip())
        except ValueError as exc:
            raise ValueError(f"invalid device index: {part!r}") from exc
        if device < 0:
            raise ValueError("device indices must be non-negative")
        if device in devices:
            raise ValueError(f"device listed more than once: {device}")
        devices.append(device)
    if not devices:
        raise ValueError("at least one device is required")
    return devices


def run_batch(operators, devices, input_json, runs, timeout_args, *, source_commit=None):
    jobs = queue.Queue()
    for operator in operators:
        jobs.put(operator)

    result_lock = threading.Lock()
    active_lock = threading.Lock()
    results = {}
    active = {}
    stop = threading.Event()
    progress_lock = threading.Lock()
    total = len(operators)
    started = 0
    completed = 0

    def progress(message):
        with progress_lock:
            line = f"[batch] {message}"
            print(line, flush=True)

    def run_child(operator, device, source, output_dir):
        command = [
            sys.executable,
            str(source / "musa_dev/build_site/evaluate.py"),
            operator,
            str(device),
            str(input_json),
            str(output_dir),
            *timeout_args,
        ]
        env = os.environ.copy()
        if source_commit is not None:
            env[COMPARISON_SOURCE_COMMIT] = source_commit
        try:
            with active_lock:
                if stop.is_set():
                    return 130, "batch interrupted"
                process = subprocess.Popen(
                    command,
                    cwd=source,
                    env=env,
                    start_new_session=True,
                    stdout=subprocess.DEVNULL,
                )
                active[device] = process
            try:
                return process.wait(), None
            finally:
                with active_lock:
                    active.pop(device, None)
        except OSError as exc:
            return 1, f"unable to start evaluator: {exc}"

    def worker(device):
        nonlocal completed, started
        while not stop.is_set():
            try:
                operator = jobs.get_nowait()
            except queue.Empty:
                return
            with result_lock:
                started += 1
                position = started
            progress(f"start {position}/{total}: {operator} on MUSA {device}")
            try:
                returncode, failures = 0, []
                for source, output_dir in runs:
                    code, message = run_child(operator, device, source, output_dir)
                    if code:
                        returncode = code
                        failures.append(f"{output_dir.name}: {message or f'exit {code}'}")
                error = "; ".join(failures) or None
            except BaseException as exc:
                returncode, error = 130, f"worker interrupted: {exc}"
            with result_lock:
                results[operator] = {"device": device, "returncode": returncode, "error": error}
                completed += 1
                finished = completed
            jobs.task_done()
            detail = "ok" if returncode == 0 else f"exit {returncode}"
            suffix = f" - {error}" if error else ""
            progress(f"done {finished}/{total}: {operator} on MUSA {device} ({detail}){suffix}")

    progress(f"queued {total} operators on devices {','.join(map(str, devices))}")
    workers = [threading.Thread(target=worker, args=(device,), daemon=True) for device in devices]
    for worker_thread in workers:
        worker_thread.start()
    interrupted = False
    try:
        jobs.join()
    except KeyboardInterrupt:
        interrupted = True
        stop.set()
        with active_lock:
            processes = list(active.values())
        for process in processes:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGINT)
    finally:
        stop.set()
        for worker_thread in workers:
            worker_thread.join()

    if interrupted:
        return 130
    failures = [operator for operator in operators if results[operator]["returncode"] != 0]
    for operator in failures:
        result = results[operator]
        reason = result["error"] or f"evaluator exit {result['returncode']}"
        print(f"batch failure: {operator} on MUSA {result['device']}: {reason}", file=sys.stderr)
    print(
        f"batch complete: {len(operators) - len(failures)}/{len(operators)} succeeded",
        flush=True,
    )
    return 1 if failures else 0


def snapshot_sources(destination):
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
    )
    for name in dict.fromkeys(os.fsdecode(paths).split("\0")[:-1]):
        source = ROOT / name
        if source.is_symlink() or source.is_file():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target, follow_symlinks=False)


def comparison_metrics(operator, mapping, path):
    if not path.is_file():
        return "no result", {}, set()
    reporting = result_reporting()
    record = json.loads(path.read_text(encoding="utf-8"))
    errors = record.get("errors", [])
    test = reporting.correctness_status(operator, mapping["test"], record, errors, None)
    bench = reporting.benchmark_status(operator, mapping["bench"], record, errors, None)
    outcome = reporting.combined_result(record, errors, test, bench)
    if outcome not in ("meets_80", "below_80"):
        return outcome, {}, set()
    rows = [
        {
            "name": case["case_id"],
            **reporting.benchmark_timings(case, reporting.case_properties(case)),
        }
        for case in record["bench_cases"]
    ]
    benchmark = {"rows": rows}
    reporting.summarize_performance(
        {"operators": [{"result": outcome, "benchmark": benchmark}], "summary": {}}
    )
    comparable = {row["name"] for row in rows if row["ratio"] is not None}
    return outcome, benchmark, comparable


def report_comparison(operators, mappings, historical, current):
    metrics = result_reporting().SPEEDUP_METRICS
    print(
        "Operator | "
        + " | ".join(f"{label} (old → current; change)" for label, _ in metrics.values())
    )
    unavailable = False
    for operator in operators:
        old_status, old, old_cases = comparison_metrics(
            operator, mappings[operator], historical / f"{operator}.json"
        )
        new_status, new, new_cases = comparison_metrics(
            operator, mappings[operator], current / f"{operator}.json"
        )
        same_cases = bool(old_cases) and old_cases == new_cases
        columns = []
        for metric in metrics:
            before, after = old.get(metric), new.get(metric)
            old_value = f"{before:.4f}x" if before is not None else old_status
            new_value = f"{after:.4f}x" if after is not None else new_status
            change = f"{after / before - 1:+.2%}" if same_cases else "N/A"
            columns.append(f"{old_value} → {new_value} ({change})")
        suffix = (
            " [different comparable cases]" if old_cases and new_cases and not same_cases else ""
        )
        print(f"{operator} | " + " | ".join(columns) + suffix)
        unavailable |= not same_cases
    return int(unavailable)


def compare_kernels(revision, operators, devices, input_json, mappings, worker_args):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"],
        cwd=ROOT,
        text=True,
    ).strip()
    source_commit = evaluation_commit()
    with tempfile.TemporaryDirectory(prefix="tileops-kernel-compare-") as scratch:
        directory = Path(scratch)
        current, historical = directory / "current", directory / "historical"
        old_results, new_results = directory / "historical-results", directory / "current-results"
        mapping = directory / "collect.json"
        shutil.copyfile(input_json, mapping)
        archive = directory / "kernels.tar"
        subprocess.run(
            ["git", "archive", "--format=tar", "-o", str(archive), f"{commit}:{MUSA_KERNELS}"],
            cwd=ROOT,
            check=True,
        )
        snapshot_sources(current)
        shutil.copytree(
            current,
            historical,
            symlinks=True,
            ignore=lambda path, _names: {MUSA_KERNELS.name}
            if Path(path) == current / MUSA_KERNELS.parent
            else set(),
        )
        with tarfile.open(archive) as files:
            files.extractall(historical / MUSA_KERNELS, filter="data")
        print(f"Comparing {MUSA_KERNELS} at {commit[:12]} → current {source_commit}", flush=True)
        status = run_batch(
            operators,
            devices,
            mapping,
            ((historical, old_results), (current, new_results)),
            worker_args,
            source_commit=source_commit,
        )
        if status == 130:
            return status
        reported = report_comparison(operators, mappings, old_results, new_results)
        return status or reported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--clear", action="store_true", help="overwrite mapped results with Failed placeholders"
    )
    modes.add_argument("--batch", action="store_true", help="evaluate mapped operators across GPUs")
    modes.add_argument(
        "--compare", metavar="HASH", help="compare historical and current MUSA kernels"
    )
    parser.add_argument(
        "--devices",
        help="comma-separated physical MUSA device indices for batch or comparison runs",
    )
    parser.add_argument(
        "--operators",
        help="comma-separated operator class names for batch or comparison runs",
    )
    parser.add_argument(
        "--family",
        help="evaluate every operator in a manifest family (default device: 0)",
    )
    parser.add_argument(
        "--isolate-bench",
        action=argparse.BooleanOptionalAction,
        help="force separate or shared benchmark processes (default: infer from previous results)",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="stop the current operator after its first failure; continue other operators",
    )
    timeouts = parser.add_mutually_exclusive_group()
    timeouts.add_argument(
        "--timeout-per-case",
        type=float,
        help=f"seconds per mapped test or benchmark case (default: {DEFAULT_TIMEOUT_PER_CASE})",
    )
    timeouts.add_argument(
        "--timeout",
        type=float,
        help="override the case-based budget with a fixed total in seconds per operator",
    )
    parser.add_argument("arguments", nargs="*", metavar="ARG")
    args = parser.parse_args()
    default_output = DEFAULT_ROOT / datetime.datetime.now().strftime("%Y%m%d")
    if args.clear:
        if len(args.arguments) not in (0, 2):
            parser.error("--clear expects: [<mapping JSON> <output directory>]")
        if (
            args.family
            or args.operators
            or args.devices
            or args.isolate_bench is not None
            or args.fail_fast
            or args.timeout is not None
            or args.timeout_per_case is not None
        ):
            parser.error("--clear cannot be combined with evaluation options")
        input_json, output_dir = (
            map(Path, args.arguments) if args.arguments else (DEFAULT_MAPPING, default_output)
        )
        try:
            clear_results(input_json, output_dir)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return 0

    timeout = args.timeout if args.timeout is not None else args.timeout_per_case
    if timeout is None:
        timeout = DEFAULT_TIMEOUT_PER_CASE
    timeout_flag = "--timeout" if args.timeout is not None else "--timeout-per-case"
    if not math.isfinite(timeout) or timeout <= 0:
        parser.error(f"{timeout_flag} must be positive")

    if args.family is not None and args.operators is not None:
        parser.error("--family and --operators cannot be combined")
    if args.compare is not None:
        if not (args.operators or args.family):
            parser.error("--compare requires --operators or --family")
        if args.arguments:
            parser.error("--compare uses the default mapping and cannot publish results")

    if args.batch or args.family or args.compare is not None:
        if len(args.arguments) not in (0, 2):
            parser.error("batch evaluation expects: [<mapping JSON> <output directory>]")
        if args.batch and not args.devices and not args.family:
            parser.error("--batch requires --devices")
        if args.operators and not args.operators.strip(","):
            parser.error("--operators must name at least one operator")
        try:
            devices = parse_devices(args.devices or "0")
            input_json = Path(args.arguments[0]).resolve() if args.arguments else DEFAULT_MAPPING
            output_dir = Path(args.arguments[1]).resolve() if args.arguments else default_output
            mappings = load_mapping(input_json)
            if args.family:
                from tileops.manifest import load_manifest

                manifest = load_manifest()
                families = sorted({entry["family"] for entry in manifest.values()})
                if args.family not in families:
                    parser.error(
                        f"unknown family {args.family!r}; choose from: {', '.join(families)}"
                    )
                operators = sorted(
                    name
                    for name, entry in manifest.items()
                    if entry["family"] == args.family and name in mappings
                )
                print(f"family {args.family}: {len(operators)} operators", flush=True)
            elif args.operators:
                operators = list(dict.fromkeys(name.strip() for name in args.operators.split(",")))
            else:
                operators = sorted(
                    name
                    for name, mapping in mappings.items()
                    if isinstance(mapping, dict) and (mapping.get("test") or mapping.get("bench"))
                )
            if not operators:
                parser.error("no operators with mapped cases")
            for operator in operators:
                if not operator.isidentifier():
                    raise ValueError(f"operator must be a Python class name: {operator!r}")
                load_mapping(input_json, operator)
        except ValueError as exc:
            parser.error(str(exc))
        worker_args = [timeout_flag, str(timeout)]
        if args.isolate_bench is not None:
            worker_args.append("--isolate-bench" if args.isolate_bench else "--no-isolate-bench")
        if args.fail_fast:
            worker_args.append("--fail-fast")
        if args.compare is not None:
            try:
                return compare_kernels(
                    args.compare, operators, devices, input_json, mappings, worker_args
                )
            except (OSError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as exc:
                parser.error(str(exc))
        return run_batch(operators, devices, input_json, ((ROOT, output_dir),), worker_args)

    if len(args.arguments) not in (2, 4):
        parser.error("expects: <operator> <device> [<mapping JSON> <output directory>]")
    if args.devices or args.operators:
        parser.error("--devices and --operators are only valid with --batch")
    operator, device_text = args.arguments[:2]
    input_json = Path(args.arguments[2]).resolve() if len(args.arguments) == 4 else DEFAULT_MAPPING
    output_dir = Path(args.arguments[3]).resolve() if len(args.arguments) == 4 else default_output
    try:
        device = int(device_text)
    except ValueError:
        parser.error("device must be a non-negative integer")
    if device < 0:
        parser.error("device must be a non-negative integer")
    if not operator.isidentifier():
        parser.error("operator must be a Python class name")
    try:
        mapping = load_mapping(input_json, operator)
    except ValueError as exc:
        parser.error(str(exc))
    if args.timeout is None:
        timeout *= len(mapping["test"]) + len(mapping["bench"])
    return evaluate_operator(
        operator,
        device,
        mapping,
        output_dir,
        timeout,
        isolate_bench=args.isolate_bench,
        fail_fast=args.fail_fast,
    )


if __name__ == "__main__":
    sys.exit(main())
