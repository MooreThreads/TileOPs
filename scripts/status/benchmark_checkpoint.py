"""Persist real pytest events and profiling properties without changing cases."""

import json
import os
import time


def _append(record):
    path = os.environ.get("TILEOPS_BENCHMARK_CHECKPOINT")
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    record.update(timestamp=time.time(), worker_pid=os.getpid())
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def pytest_runtest_logstart(nodeid, location):
    _append({"event": "case_started", "nodeid": nodeid})


def pytest_runtest_logreport(report):
    _append(
        {
            "event": "report",
            "nodeid": report.nodeid,
            "when": report.when,
            "outcome": report.outcome,
            "longrepr": report.longreprtext if report.outcome != "passed" else None,
            "duration": report.duration,
            "user_properties": list(getattr(report, "user_properties", ())),
        }
    )
