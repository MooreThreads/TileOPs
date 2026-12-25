"""Build a static evaluation page from collect and evaluate JSON files."""

from __future__ import annotations

import argparse
import ast
import html
import importlib.util
import json
import math
import os
import re
import statistics
from collections import Counter
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = Path.home() / ".tileops"
EVALUATION_DIRECTORY = "evaluation"
DEFAULT_SPEEDUP_METRIC = "min_ratio"
SPEEDUP_METRICS = {
    "min_ratio": ("Min", "The smallest per-case speedup."),
    "total_speedup": (
        "Sum",
        "Sum of the fastest comparable baseline device times ÷ sum of the corresponding TileOPs "
        "device times.",
    ),
    "geomean_speedup": ("GeoMean", "The geometric mean of the per-case speedups."),
}
RESULT_CATEGORIES = {
    "green": {
        "minimum": 1.05,
        "label": "≥1.05x",
        "color": "#00ff00",
        "description": "Faster than the baseline",
    },
    "blue": {
        "minimum": 0.95,
        "label": "[0.95x, 1.05x)",
        "color": "#2583e6",
        "description": "On par with the baseline",
    },
    "yellow": {
        "minimum": 0.8,
        "label": "[0.8x, 0.95x)",
        "color": "#ffff00",
        "description": "Slower than the baseline",
    },
    "orange": {
        "label": "<0.8x",
        "color": "#f07825",
        "description": "Performance needs attention",
    },
    "red": {"label": "Failed", "color": "#ff0000"},
}
SHARED_RESULT_CATEGORIES = ("red",)
SPEEDUP_CATEGORIES = {
    key: category
    for key, category in RESULT_CATEGORIES.items()
    if key not in SHARED_RESULT_CATEGORIES
}
EVALUATION_FAILURE_LABELS = {
    "failed": "Failed",
    "timeout": "Timeout",
    "unavailable": "Unavailable",
    "no_reference": "No Baseline",
}
RESULT_CSS = """.result-category { color: color-mix(in srgb, var(--result-color) 40%, #111827); }
[data-theme="dark"] .result-category { color: color-mix(in srgb, var(--result-color) 65%, #cbd5e1); }
td.result-category { font-weight: 600; }
.result-heading { display: flex; align-items: center; gap: 8px; position: relative; margin: 0 0 8px; }
.result-heading h2 { margin: 0; font-size: 19px; }
.result-help summary, .column-help button { list-style: none; cursor: pointer;
  border: 1px solid var(--line); border-radius: 50%; color: var(--muted);
  background: var(--card); width: 1.5rem;
  line-height: 1.4rem; text-align: center; font-weight: 700; }
.result-help summary::-webkit-details-marker { display: none; }
.result-help summary:hover, .result-help summary:focus-visible,
.column-help button:hover, .column-help button:focus-visible { color: var(--ink); }
.result-help-content { position: absolute; z-index: 2; top: calc(100% + 4px); left: 0;
  width: min(620px, 100%); box-sizing: border-box; padding: 12px 16px; color: var(--ink);
  background: var(--card); border: 1px solid var(--line); border-radius: 8px; box-shadow: var(--shadow); }
.result-help-content p { margin: 0 0 8px; }
.result-help-content p:last-child { margin-bottom: 0; }
.result-rows { display: grid; gap: 8px; }
.result-row { display: grid; grid-template-columns: 5rem minmax(0, 1fr); align-items: center; gap: 8px; }
.result-row[hidden] { display: none; }
.result-row h3 { margin: 0; font-size: .95rem; }
.result-shared, .result-legend { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 12px; }
.result-shared { margin-bottom: 4px; }
.result-shared-control { display: inline-flex; align-items: center; gap: .55em; padding: 6px 10px;
  border: 1px solid var(--line); border-radius: 6px; background: var(--card);
  color: var(--ink); font: inherit; font-size: .85rem; }
.result-bar { display: flex; min-height: 44px; overflow: hidden; border-radius: 6px; }
.result-band { display: grid; place-items: center; flex: var(--count) 1 0; min-width: 2.3rem;
  padding: 0; border: 0; background: var(--result-color); color: #111827; font: inherit;
  font-weight: 700; font-variant-numeric: tabular-nums; }
.result-legend { color: var(--muted); font-size: .82rem; }
.result-legend span { display: inline-flex; gap: 5px; align-items: center; }
.result-legend i { width: 10px; height: 10px; border-radius: 2px; background: var(--result-color); }
button.result-shared-control, button.result-band { cursor: pointer; }
button.result-shared-control[aria-pressed="true"], button.result-shared-control:focus-visible {
  border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
button.result-band:hover { filter: brightness(1.08); }
button.result-band[aria-pressed="true"], button.result-band:focus-visible {
  outline: 2px solid #111827; outline-offset: -4px; box-shadow: inset 0 0 0 3px white; }
@media (max-width: 420px) { .result-row { grid-template-columns: minmax(0, 1fr); gap: 4px; } }
"""
METRIC_SWITCH_CSS = """#result-metrics { display: flex; flex-wrap: wrap; gap: 4px; margin-left: auto; }
#result-metrics button { font: inherit; font-size: .85rem; padding: 4px 10px;
  color: var(--ink); background: var(--card); border: 1px solid var(--line);
  border-radius: 6px; cursor: pointer; }
#result-metrics button[aria-pressed=true] { background: var(--accent);
  border-color: var(--accent); color: white; }
"""
METRIC_SWITCH_SCRIPT = """
<script>
const resultMetrics = document.getElementById('result-metrics');
resultMetrics.addEventListener('click', event => {
  const button = event.target.closest('[data-metric]');
  if (!button) return;
  resultMetrics.querySelectorAll('[data-metric]').forEach(option =>
    option.setAttribute('aria-pressed', String(option === button)));
  document.querySelectorAll('[data-count-metric]').forEach(content => {
    content.hidden = content.dataset.countMetric !== button.dataset.metric;
  });
});
</script>
"""
CHANGE_SORT_CSS = """.change-table th button { display: block; width: 100%; padding: 0; border: 0;
  background: none; color: inherit; font: inherit; cursor: pointer; text-align: left; }
.change-table th[aria-sort="ascending"], .change-table th[aria-sort="descending"] { color: var(--ink); }
"""
CHANGE_SORT_SCRIPT = """
<script>
const changeTables = document.querySelectorAll('.change-table');
let changeColumn = 0;
let changeDirection = 1;

function compareChangeRows(left, right) {
  const operatorOrder = left.cells[0].textContent.localeCompare(right.cells[0].textContent);
  if (changeColumn === 0) return changeDirection * operatorOrder;
  const before = left.cells[changeColumn].dataset.value;
  const after = right.cells[changeColumn].dataset.value;
  if (!before || !after) return Number(!before) - Number(!after) || operatorOrder;
  return changeDirection * (Number(before) - Number(after)) || operatorOrder;
}

changeTables.forEach(table => {
  table.tHead.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button) return;
    const column = button.parentElement.cellIndex;
    changeDirection = column === changeColumn ? -changeDirection : 1;
    changeColumn = column;
    changeTables.forEach(panel => {
      const body = panel.tBodies[0];
      body.append(...Array.from(body.rows).sort(compareChangeRows));
      Array.from(panel.tHead.rows[0].cells).forEach((header, index) => {
        const active = index === changeColumn;
        const order = changeDirection > 0 ? 'ascending' : 'descending';
        header.setAttribute('aria-sort', active ? order : 'none');
        header.querySelector('.sort-indicator').textContent = active ? (changeDirection > 0 ? ' ↑' : ' ↓') : '';
      });
    });
  });
});
</script>
"""


def escape(value):
    return html.escape(str(value), quote=True)


def result_heading(controls=""):
    return (
        '<div class="result-heading"><h2>Performance results</h2>'
        '<details class="result-help"><summary aria-label="What do these result categories mean?">?</summary>'
        '<div class="result-help-content"><p>Each metric counts each operator once. A case’s '
        "speedup is <b>fastest comparable baseline device time ÷ TileOPs device time</b>. "
        "Cases explicitly marked not comparable are excluded from operator-level speedup. "
        "Every remaining case must have a ratio.</p><p>"
        + "<br>".join(
            f"<b>{label}:</b> {description}" for label, description in SPEEDUP_METRICS.values()
        )
        + "</p><p>"
        + "<br>".join(
            f"<b>{key.capitalize()} {escape(category['label'])}:</b> {category['description']}"
            for key, category in SPEEDUP_CATEGORIES.items()
        )
        + "</p><p>Failed (red) includes failed, timed-out, "
        "incomplete, or unavailable evaluations, as well as No Baseline. "
        "No Baseline means there are no comparable ratios or a non-excluded case is missing one. "
        "The bars show the speedup bands; All and Failed are shown once above them.</p>"
        f"</div></details>{controls}</div>"
    )


def result_counts(operators):
    return {
        metric: Counter(result_category(operator, metric) for operator in operators)
        for metric in SPEEDUP_METRICS
    }


def result_control(content, category, css_class, title, style, interactive):
    attrs = f'class="{css_class}" title="{escape(title)}"'
    if style:
        attrs += f' style="{style}"'
    if not interactive:
        return f"<span {attrs}>{content}</span>"
    pressed = "false" if category else "true"
    return (
        f'<button {attrs} type="button" data-category="{category}" '
        f'aria-pressed="{pressed}" aria-label="{escape(title)}">{content}</button>'
    )


def result_summary(total, counts, *, interactive=False):
    shared_counts = counts[DEFAULT_SPEEDUP_METRIC]
    all_control = result_control(
        f"All <strong>{total}</strong>",
        "",
        "result-shared-control",
        f"All: {total}",
        "",
        interactive,
    )
    shared_controls = "".join(
        result_control(
            f"{RESULT_CATEGORIES[category]['label']} <strong>{shared_counts[category]}</strong>",
            category,
            "result-shared-control result-category",
            f"{RESULT_CATEGORIES[category]['label']}: {shared_counts[category]}",
            f"--result-color:{RESULT_CATEGORIES[category]['color']}",
            interactive,
        )
        for category in SHARED_RESULT_CATEGORIES
    )
    rows = []
    for metric, (label, _) in SPEEDUP_METRICS.items():
        bands = "".join(
            result_control(
                counts[metric][key],
                key,
                "result-band",
                f"{label} · {category['label']}: {counts[metric][key]}",
                f"--count:{counts[metric][key]};--result-color:{category['color']}",
                interactive,
            )
            for key, category in SPEEDUP_CATEGORIES.items()
        )
        visibility = (
            ""
            if interactive
            else f' data-count-metric="{metric}"'
            + (" hidden" if metric != DEFAULT_SPEEDUP_METRIC else "")
        )
        rows.append(
            f'<div class="result-row" data-metric="{metric}"{visibility}>'
            f'<h3>{label}</h3><div class="result-bar" role="group" aria-label="{label}">{bands}</div></div>'
        )
    legend = "".join(
        f'<span style="--result-color:{category["color"]}" title="{escape(category["description"])}">'
        '<i aria-hidden="true"></i>'
        f"{escape(category['label'])}</span>"
        for category in SPEEDUP_CATEGORIES.values()
    )
    return (
        '<section class="result-rows" id="speedup-results" aria-label="Speedup results">'
        f'<div class="result-shared" role="group" aria-label="Overall">{all_control}{shared_controls}</div>'
        f'{"".join(rows)}<div class="result-legend">{legend}</div></section>'
    )


def column_heading(key, label, description, numeric=False):
    panel_id = f"help-{key}"
    numeric_class = ' class="num"' if numeric else ""
    return (
        f'<th data-sort="{key}" scope="col"{numeric_class}><span class="sort-label">{label}</span> '
        f'<span class="column-help"><button type="button" popovertarget="{panel_id}" '
        f'aria-label="What is {label}?">?</button>'
        f'<span id="{panel_id}" class="column-help-content" popover>{description}</span>'
        "</span></th>"
    )


def result_category(operator, metric):
    if operator["result"] in EVALUATION_FAILURE_LABELS:
        return "red"
    ratio = operator["benchmark"][metric]
    if ratio is None:
        return "red"
    return next(
        (
            key
            for key, category in RESULT_CATEGORIES.items()
            if "minimum" in category and ratio >= category["minimum"]
        ),
        "orange",
    )


def number(value):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return f"{value:.6g}"
    return "—"


def load_results(mapping_path, results_dir, overlays=()):
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))["ops"]
    operators = []
    for name, cases in sorted(mapping.items()):
        path = results_dir / f"{name}.json"
        record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if record is not None and record.get("operator") != name:
            raise ValueError(f"{path}: operator does not match filename")
        errors = record.get("errors", []) if record else []
        operators.append((name, cases, record, errors, {}, False))
    if overlays:
        positions = {item[0]: index for index, item in enumerate(operators)}
        for overlay in overlays:
            if not overlay.is_dir():
                continue
            for item in load_results(mapping_path, overlay):
                name, _, record, errors, _, _running = item
                if record is not None or errors:
                    operators[positions[name]] = item
    return operators


def correctness_status(operator, expected, record, errors, _events):
    cases = record.get("test_cases", [])
    counts = Counter()
    for case in cases:
        props = case_properties(case)
        executed = [name for name in str(props.get("executed", "")).split(",") if name]
        status = case["status"]
        if status == "passed" and executed and operator not in executed:
            continue
        if status == "failed" and executed and executed[-1] != operator:
            if operator in executed[:-1]:
                counts["passed"] += 1
            continue
        counts[status] += 1
    if counts["failed"]:
        return "partial" if counts["passed"] else "failed"
    if counts["timeout"]:
        return "timeout"
    if any(error.startswith("test: pytest exit") for error in errors):
        return "failed"
    if any(error.startswith("test:") or error == "total timeout" for error in errors):
        return "unavailable"
    if counts["passed"]:
        return "supported"
    return "skipped" if counts["skipped"] or counts["deselected"] else "no_cases"


def benchmark_status(operator, expected, record, errors, _events):
    cases = record.get("bench_cases", [])
    if any(case["status"] == "failed" for case in cases):
        return "failed"
    if (
        any(case["status"] == "timeout" for case in cases)
        or any(error in ("bench: case timeout", "bench: total timeout") for error in errors)
        or ("total timeout" in errors and record.get("bench_started_at"))
    ):
        return "timeout"
    if any(error.startswith("bench: pytest exit") for error in errors):
        return "failed"
    if not cases:
        return "unavailable"
    ratios = []
    missing_ratio = False
    mismatches = 0
    for case in cases:
        props = case_properties(case)
        mismatches += props.get("op") not in (None, operator)
        row = benchmark_timings(case, props)
        comparison = fastest_comparison(row)
        if comparison is not None:
            tileops, baseline, _ = comparison
            ratios.append(baseline / tileops)
        elif not row["excluded_from_speedup"]:
            missing_ratio = True
    if set(expected) - {case["case_id"] for case in cases}:
        return "incomplete"
    if mismatches:
        return "failed"
    if missing_ratio or not ratios:
        return "no_comparable_reference"
    return performance_result(min(ratios))


def performance_result(min_ratio):
    if min_ratio is None:
        return "no_reference"
    return "meets_80" if min_ratio >= 0.8 else "below_80"


def phase_summary(expected, actual):
    actual_ids = {case["case_id"] for case in actual}
    counts = Counter(case["status"] for case in actual)
    missing = len(set(expected) - actual_ids)
    deselected = f"{counts['deselected']} CUDA-only / " if counts["deselected"] else ""
    timed_out = f"{counts['timeout']} timed out / " if counts["timeout"] else ""
    return (
        f"{counts['passed']} passed / {counts['failed']} failed / "
        f"{counts['skipped']} skipped / {deselected}{timed_out}{missing} without result"
    )


def numeric_value(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def case_properties(case):
    properties = dict(case.get("properties") or {})
    baselines = case.get("baselines") or []
    tileops = next((item for item in baselines if item.get("name") == "tileops"), None)
    tileops_busy = numeric_value(tileops.get("device_busy_ms")) if tileops else None
    alternatives = [
        item
        for item in baselines
        if item.get("name") != "tileops" and not item["name"].startswith("tileops_")
    ]
    references = [
        item
        for item in alternatives
        if not item.get("reason")
        and (busy := numeric_value(item.get("device_busy_ms"))) is not None
        and busy > 0
    ]
    if case["status"] == "passed" and (tileops_busy or 0) > 0:
        if references:
            properties.setdefault("baseline_status", "measured")
        elif not alternatives or all(item.get("reason") for item in alternatives):
            properties.setdefault("baseline_status", "no_comparable_reference")
    if tileops:
        properties.setdefault("tileops_device_busy_ms", tileops.get("device_busy_ms"))
        properties.setdefault("tileops_timing", tileops.get("timing_method"))
    if tileops_busy:
        for item in references:
            name = item.get("name")
            busy = numeric_value(item.get("device_busy_ms"))
            if name and busy:
                properties.setdefault(f"{name}_ratio", busy / tileops_busy)
    return properties


def benchmark_timings(case, properties):
    entries = {entry["name"]: entry for entry in case.get("baselines", [])}
    tileops_busy = numeric_value(entries.get("tileops", {}).get("device_busy_ms"))
    references = [
        entry
        for tag, entry in entries.items()
        if tag != "tileops" and not tag.startswith("tileops_")
    ]
    return {
        "state": case["status"],
        "tileops_device_busy_ms": tileops_busy,
        "excluded_from_speedup": (
            case["status"] == "passed"
            and (tileops_busy or 0) > 0
            and bool(references)
            and all(
                (entry.get("reason") or "").startswith("noncomparable:") for entry in references
            )
        ),
        "alternatives": {
            tag: {
                "device_busy_ms": numeric_value(entry.get("device_busy_ms")),
                "ratio": (
                    numeric_value(properties.get(f"{tag}_ratio"))
                    if not entry.get("reason")
                    else None
                ),
            }
            for tag, entry in entries.items()
            if tag != "tileops"
        },
    }


def fastest_comparison(row):
    tileops = numeric_value(row["tileops_device_busy_ms"])
    if row["state"] != "passed" or (tileops or 0) <= 0:
        return None
    timings = {
        tag: busy
        for tag, reference in row["alternatives"].items()
        if not tag.startswith("tileops_")
        and (numeric_value(reference.get("ratio")) or 0) > 0
        and (busy := numeric_value(reference.get("device_busy_ms"))) is not None
        and busy > 0
    }
    if not timings:
        return None
    fastest = min(timings.values())
    return tileops, fastest, {tag for tag, time in timings.items() if time == fastest}


def skip_reason(reason):
    if reason.startswith("("):
        try:
            location = ast.literal_eval(reason)
        except (SyntaxError, ValueError):
            location = None
        if isinstance(location, tuple) and len(location) == 3 and isinstance(location[2], str):
            reason = location[2]
    return reason.removeprefix("Skipped:").lstrip()


def cases_table(cases, benchmark):
    if not cases:
        return '<p class="muted">No recorded cases.</p>'
    rows = []
    for case in cases:
        reason = case.get("reason") if case["status"] in ("skipped", "deselected") else None
        if reason and case["status"] == "skipped":
            reason = skip_reason(reason)
        details = (
            f"<details><summary>Details</summary><pre>{escape(reason)}</pre></details>"
            if reason
            else ""
        )
        timing = ""
        if benchmark:
            if case.get("inputs") is not None:
                details += (
                    "<details><summary>Inputs</summary><pre>"
                    f"{escape(json.dumps(case['inputs'], ensure_ascii=False, indent=2))}"
                    "</pre></details>"
                )
            entries = case.get("baselines", [])
            tileops = next((entry for entry in entries if entry.get("name") == "tileops"), None)
            lines = []
            for entry in entries:
                text = (
                    f"{entry.get('name', '—')}: {number(entry.get('device_busy_ms'))} ms"
                    f" busy / {number(entry.get('latency_ms'))} ms latency"
                    f" ({entry.get('timing_method') or 'timing unknown'})"
                )
                busy = entry.get("device_busy_ms")
                tile_busy = tileops.get("device_busy_ms") if tileops else None
                if (
                    case.get("status") == "passed"
                    and entry.get("name") != "tileops"
                    and not entry.get("reason")
                    and isinstance(busy, (int, float))
                    and isinstance(tile_busy, (int, float))
                    and math.isfinite(busy)
                    and math.isfinite(tile_busy)
                    and busy > 0
                    and tile_busy > 0
                ):
                    text += f" · {busy / tile_busy:.4f}x"
                if entry.get("reason"):
                    text += " · not comparable"
                lines.append(escape(text))
            timing = (
                f"<td>{number(case.get('duration_seconds'))}</td>"
                f"<td>{'<br>'.join(lines) or '—'}</td>"
            )
        rows.append(
            f"<tr><td><code>{escape(case['case_id'])}</code>{details}</td>"
            f"<td>{escape(case['status'])}</td>{timing}</tr>"
        )
    timing_heading = "<th>Duration (s)</th><th>Device time / comparison</th>" if benchmark else ""
    return (
        '<div class="scroll"><table><thead><tr><th>Case</th><th>Result</th>'
        f"{timing_heading}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def load_history(mapping_path, directories, operators):
    selected = {
        name: record.get("id") if record else None for name, _, record, _, _, _ in operators
    }
    history = {}
    seen = set()
    for directory in directories:
        if not directory.is_dir():
            continue
        for name, expected, record, errors, _, _ in load_results(mapping_path, directory):
            if record is None or record.get("id") == selected[name]:
                continue
            key = (name, record.get("id"))
            if key in seen:
                continue
            seen.add(key)
            history.setdefault(name, []).append((expected, record, errors))
    return history


def history_table(entries):
    if not entries:
        return ""
    sections = []
    for expected, record, _errors in entries:
        test = record.get("test_cases", [])
        bench = record.get("bench_cases", [])
        identity = f"{record.get('id', 'unknown')} · {record.get('test_started_at', 'start time unavailable')}"
        sections.append(
            f"<details><summary>Earlier evaluation — {escape(identity)}</summary>"
            f"<details><summary>Test — {escape(phase_summary(expected.get('test', []), test))}</summary>"
            f"{cases_table(test, False)}</details>"
            f"<details><summary>Benchmark — {escape(phase_summary(expected.get('bench', []), bench))}</summary>"
            f"{cases_table(bench, True)}</details></details>"
        )
    return "".join(sections)


def combined_result(record, errors, test_status, bench_status):
    if record is None:
        return "unavailable"
    if test_status in ("failed", "partial") or bench_status == "failed":
        return "failed"
    if any(case["status"] == "failed" for case in record.get("bench_cases", [])):
        return "failed"
    if "timeout" in (test_status, bench_status) or any("timeout" in error for error in errors):
        return "timeout"
    if test_status != "supported":
        return "unavailable"
    if bench_status == "no_comparable_reference":
        return "no_reference"
    if bench_status in ("meets_80", "below_80"):
        return bench_status
    return "unavailable"


def roofline_sample(device, properties, busy_ms):
    ops = numeric_value(properties.get("tileops_flops"))
    nbytes = numeric_value(properties.get("tileops_bytes"))
    busy = numeric_value(busy_ms)
    roof = properties.get("tileops_roof_key")
    if not device or not roof or ops is None or ops < 0 or (nbytes or 0) <= 0 or (busy or 0) <= 0:
        return None
    elapsed = busy + (numeric_value(properties.get("tileops_uncounted_copy_ms")) or 0)
    return {
        "device": device,
        "roof": roof,
        "dtype": properties.get("tileops_dtype"),
        "intensity": ops / nbytes,
        "throughput": ops / elapsed * 1e-9,
    }


def _tilelang_commit() -> str:
    """Return the tilelang commit recorded in the installed tilelang package."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            value = version("tilelang_musa")
        except PackageNotFoundError:
            try:
                value = version("tilelang")
            except PackageNotFoundError:
                return ""
    except Exception:
        return ""
    match = re.search(r"\.git([0-9a-fA-F]+)", value or "")
    if match:
        return match.group(1)[:9]
    return ""


def _mtcc_commit() -> str:
    """Return the commit reported by the MUSA compiler (mcc --version)."""
    import shutil
    import subprocess

    compiler = os.environ.get("TVM_MUSA_COMPILER") or shutil.which("mcc")
    if not compiler:
        return ""
    try:
        result = subprocess.run(
            [compiler, "--version"], capture_output=True, text=True, timeout=30
        )
    except Exception:
        return ""
    text = (result.stdout or "") + (result.stderr or "")
    match = re.search(r"clang version \S+ \([^\n]*? ([0-9a-fA-F]{7,40})\)", text)
    if match:
        return match.group(1)[:9]
    return ""


def _musa_toolkit_version() -> str:
    """Return the installed MUSA toolkit version on this machine.

    Prefer ``$MUSA_HOME/version.json`` (or ``/usr/local/musa/version.json``);
    fall back to parsing ``mcc --version``.  This is the toolkit the kernels
    actually compile against, not the version torch was built with.
    """
    candidates = []
    musa_home = os.environ.get("MUSA_HOME")
    if musa_home:
        candidates.append(Path(musa_home) / "version.json")
    candidates.append(Path("/usr/local/musa/version.json"))
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            toolkit = data.get("musa_toolkits") or {}
            value = toolkit.get("version")
            if value:
                return str(value)
        except Exception:
            continue
    import shutil
    import subprocess

    compiler = os.environ.get("TVM_MUSA_COMPILER") or shutil.which("mcc")
    if not compiler:
        return ""
    try:
        result = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=30)
    except Exception:
        return ""
    text = (result.stdout or "") + (result.stderr or "")
    match = re.search(r"mcc version\s+(\S+)", text)
    return match.group(1) if match else ""


def _runtime_environment() -> dict:
    """Collect the environment chip values for the page header."""
    environment: dict[str, str] = {}
    try:
        from importlib.metadata import PackageNotFoundError, version

        environment["tilelang"] = version("tilelang_musa")
    except Exception:
        pass
    tilelang_commit = _tilelang_commit()
    if tilelang_commit:
        environment["tilelang_commit"] = tilelang_commit
    mtcc_commit = _mtcc_commit()
    if mtcc_commit:
        environment["mtcc_commit"] = mtcc_commit
    try:
        import torch

        environment.setdefault("torch", torch.__version__)
    except Exception:
        pass
    musa_version = _musa_toolkit_version()
    if not musa_version:
        try:
            import torch

            musa_version = getattr(torch.version, "musa", "")
        except Exception:
            pass
    if musa_version:
        environment.setdefault("musa", musa_version)
    try:
        import triton

        environment.setdefault("triton", triton.__version__)
    except Exception:
        pass
    return environment


def evaluation_payload(operators, history=None):
    root = Path(__file__).resolve().parents[2]
    report_spec = importlib.util.spec_from_file_location(
        "tileops_nightly_report", root / "scripts/nightly_report.py"
    )
    report = importlib.util.module_from_spec(report_spec)
    report_spec.loader.exec_module(report)
    sol_spec = importlib.util.spec_from_file_location(
        "tileops_nightly_sol", root / "scripts/nightly/sol.py"
    )
    sol_report = importlib.util.module_from_spec(sol_spec)
    sol_spec.loader.exec_module(sol_report)
    profiles = {}

    def elapsed(record, phase):
        start, end = record.get(f"{phase}_started_at"), record.get(f"{phase}_finished_at")
        if not start or not end:
            return None
        return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()

    result = []
    history = history or {}
    for name, expected, record, errors, _events, _running in operators:
        test = (record or {}).get("test_cases", [])
        bench = (record or {}).get("bench_cases", [])
        if record and record.get("musa_version"):
            aliases = {"cublaslt-best": "mublaslt-best"}
            bench = [
                {
                    **case,
                    "baselines": [
                        {**entry, "name": aliases.get(entry["name"], entry["name"])}
                        for entry in case.get("baselines", [])
                    ],
                }
                for case in bench
            ]
        device_name = (record or {}).get("device_name")
        if device_name and device_name not in profiles:
            profiles[device_name] = report.load_gpu_profile(device_name)
        profile = profiles.get(device_name)
        test_status = (
            correctness_status(name, expected.get("test", []), record, errors, None)
            if record
            else "unavailable"
        )
        bench_status = (
            benchmark_status(name, expected.get("bench", []), record, errors, None)
            if record
            else "unavailable"
        )
        counts = Counter(case["status"] for case in test)
        rows, methods = [], set()
        for case in bench:
            props = case_properties(case)
            timings = benchmark_timings(case, props)
            sol = None
            if profile is not None and case["status"] == "passed":
                sol = sol_report._compute_sol(
                    {
                        "tileops_flops": numeric_value(props.get("tileops_flops")),
                        "tileops_bytes": numeric_value(props.get("tileops_bytes")),
                        "tileops_device_busy_ms": numeric_value(
                            props.get("tileops_device_busy_ms")
                        ),
                        "tileops_roof_key": props.get("tileops_roof_key"),
                        "tileops_timing": props.get("tileops_timing"),
                        "tileops_uncounted_copy_ms": numeric_value(
                            props.get("tileops_uncounted_copy_ms")
                        )
                        or 0.0,
                    },
                    profile,
                )
            if props.get("tileops_timing"):
                methods.add(props["tileops_timing"])
            rows.append(
                {
                    **timings,
                    "name": case["case_id"],
                    "inputs": case.get("inputs"),
                    "baseline_status": props.get("baseline_status"),
                    "tflops": numeric_value(props.get("tileops_tflops")),
                    "sol": sol,
                    "roofline": (
                        roofline_sample(device_name, props, timings["tileops_device_busy_ms"])
                        if case["status"] == "passed"
                        else None
                    ),
                }
            )
        outcome = combined_result(record, errors, test_status, bench_status)
        details = ""
        baseline_environment = (record or {}).get("baseline_environment")
        if baseline_environment:
            details += f"<p>Benchmark environment: {escape(baseline_environment)}</p>"
        details += f"<details><summary>Test — {escape(phase_summary(expected.get('test', []), test))}</summary>"
        details += f"{cases_table(test, False)}</details>"
        result.append(
            {
                "op": name,
                "source": {
                    phase: ", ".join(
                        sorted({case.split("::", 1)[0] for case in expected.get(phase, [])})
                    )
                    for phase in ("test", "bench")
                },
                "correctness": {
                    "status": test_status,
                    "cases_total": len(test),
                    "passed": counts["passed"],
                    "failed": counts["failed"],
                    "skipped": counts["skipped"],
                    "torch_musa": 0,
                    "elapsed_seconds": elapsed(record or {}, "test"),
                },
                "benchmark": {
                    "elapsed_seconds": elapsed(record or {}, "bench"),
                    "timing_methods": sorted(methods),
                    "rows": rows,
                },
                "result": outcome,
                "evaluation_details": details,
            }
        )
        if record:
            result[-1].update(
                commit=record.get("commit"),
                tested_at=record.get("tested_at") or record.get("test_started_at"),
            )
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "source": {},
        "environment": _runtime_environment(),
        "summary": {"ops_total": len(result)},
        "operators": result,
    }


def summarize_performance(payload):
    for operator in payload["operators"]:
        benchmark = operator["benchmark"]
        ratios, baseline_times, tileops_times, tags = [], [], [], set()
        missing_ratio = False
        for row in benchmark["rows"]:
            comparison = fastest_comparison(row)
            row["ratio"] = None
            if comparison is None:
                missing_ratio |= not row.get("excluded_from_speedup", False)
                continue
            tileops, baseline, fastest_tags = comparison
            row["ratio"] = baseline / tileops
            row["baseline_status"] = "measured"
            ratios.append(row["ratio"])
            baseline_times.append(baseline)
            tileops_times.append(tileops)
            tags.update(fastest_tags)
        complete_ratios = bool(ratios) and not missing_ratio
        min_ratio = min(ratios) if complete_ratios else None
        benchmark.update(
            median_ratio=statistics.median(ratios) if complete_ratios else None,
            min_ratio=min_ratio,
            total_speedup=(
                math.fsum(baseline_times) / math.fsum(tileops_times) if complete_ratios else None
            ),
            geomean_speedup=statistics.geometric_mean(ratios) if complete_ratios else None,
            comparable_rows=len(ratios),
            baselines=sorted(tags),
        )
        if operator["result"] in ("meets_80", "below_80"):
            operator["result"] = performance_result(min_ratio)
        operator["categories"] = {
            metric: result_category(operator, metric) for metric in SPEEDUP_METRICS
        }
        operator["category"] = operator["categories"][DEFAULT_SPEEDUP_METRIC]
    payload["summary"]["result"] = dict(
        Counter(operator["result"] for operator in payload["operators"])
    )


def operator_family(name):
    from tileops.manifest import load_manifest

    return load_manifest().get(name, {}).get("family", "unknown")


def operator_filter_script():
    return Path(__file__).with_name("operator_filters.js").read_text(encoding="utf-8")


def page_navigation(home_href, sibling_href, sibling_label):
    return (
        f'<nav class="nav" aria-label="Pages"><a href="{escape(home_href)}">Home</a> '
        f'<a href="{escape(sibling_href)}">{sibling_label}</a></nav>'
    )


def render_evaluation(payload, home_href, roofline_href):
    for operator in payload["operators"]:
        operator["family"] = operator_family(operator["op"])
        operator.pop("signature", None)
    summarize_performance(payload)
    spec = importlib.util.spec_from_file_location(
        "tileops_status_page", ROOT / "scripts/site/status_page.py"
    )
    status_page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(status_page)
    page = status_page.render(payload, page_navigation(home_href, roofline_href, "Roofline"))
    start = page.index('<section class="cards" id="cards">')
    end = page.index("</div></section>", page.index('id="legend"', start)) + len("</div></section>")
    operators = payload["operators"]
    page = (
        page[:start]
        + result_heading()
        + result_summary(len(operators), result_counts(operators), interactive=True)
        + page[end:]
    )
    start = page.index('  return `<div class="detail-meta">', page.index("function detailHtml(o)"))
    end = page.index("\n}", start)
    page = (
        page[:start]
        + """  return `<h3>Benchmark</h3><div class="scroll">${body}</div>${o.evaluation_details || ''}`;
"""
        + page[end:]
    )
    page = page.replace(
        "return `<tr><td>${esc(workloadOf(r.name))}</td>` +",
        "return `<tr><td>${esc(workloadOf(r.name))}` + "
        "`${r.state !== 'passed' ? `<br><strong>${esc(r.state)}</strong>` : ''}</td>` +",
    )
    page = page.replace("from <code>operator_status.json</code>", "from evaluation records")
    page = page.replace(
        "This page is generated from the supplied status record",
        "This page is generated from evaluation records",
    )
    page = page.replace(
        "</style>",
        """table.sub { table-layout: fixed; min-width: 1150px; }
table.sub th:nth-child(1) { width: 12%; }
table.sub th:nth-child(2) { width: 22%; }
table.sub th:nth-child(3) { width: 6%; }
table.sub th:nth-child(4) { width: 8%; }
table.sub th:nth-child(5) { width: 9%; }
table.sub th:nth-child(6) { width: 25%; }
table.sub th:nth-child(7) { width: 8%; }
table.sub th:nth-child(8) { width: 5%; }
table.sub th:nth-child(9) { width: 5%; }
table.sub td:nth-child(6), table.sub td:nth-child(6) div {
  white-space: nowrap;
}
table.sub td:nth-child(6) { overflow: visible; }
</style>""",
        1,
    )
    page = page.replace(
        "src.git_branch + (src.git_dirty ? ' (dirty)' : '')",
        "src.git_branch ? src.git_branch + (src.git_dirty ? ' (dirty)' : '') : ''",
    )
    page = page.replace(
        "function seconds(value) {",
        """function evaluationDate(value) {
  if (!value) return '<span class="muted">—</span>';
  const timestamp = new Date(value);
  const date = timestamp.toLocaleDateString('sv-SE');
  const time = timestamp.toLocaleTimeString('en-GB');
  return `<time class="evaluation-date" datetime="${esc(value)}">` +
    `<span>${esc(date)}</span><small>${esc(time)}</small></time>`;
}

function seconds(value) {""",
    )
    page = page.replace(
        '      <th data-sort="family">Family</th>\n',
        '      <th data-sort="family">Family</th>\n'
        '      <th data-sort="tested_at" title="Test start in your local time">Date</th>\n'
        '      <th data-sort="commit">Commit</th>\n',
    )
    page = page.replace(
        "    case 'family': return o.family || '';\n",
        "    case 'family': return o.family || '';\n"
        "    case 'tested_at': return o.tested_at ? Date.parse(o.tested_at) : -Infinity;\n"
        "    case 'commit': return o.commit || '';\n",
    )
    page = page.replace(
        "    case 'cases': return o.correctness.cases_total;\n",
        "    case 'passed':\n"
        "    case 'failed':\n"
        "    case 'skipped': return o.correctness[key] ?? 0;\n",
    )
    page = page.replace(
        '      <td class="muted">${esc(o.family)}</td>\n',
        '      <td class="muted">${esc(o.family)}</td>\n'
        "      <td>${evaluationDate(o.tested_at)}</td>\n"
        "      <td><code>${esc(o.commit || '—')}</code></td>\n",
    )
    page = page.replace(
        '      <td class="num">${seconds(\n'
        "        (c.elapsed_seconds ?? 0) + (o.benchmark.elapsed_seconds ?? 0))}</td>\n",
        "",
    )
    page = page.replace(
        "      ${refCell(o.benchmark.baselines)}\n",
        "      ${refCell(o.benchmark.baselines)}\n"
        '      <td class="num">${seconds(\n'
        "        c.elapsed_seconds == null || o.benchmark.elapsed_seconds == null ? null :\n"
        "        c.elapsed_seconds + o.benchmark.elapsed_seconds)}</td>\n",
    )
    page = page.replace('      <th data-sort="test_time" class="num">Test s</th>\n', "")
    page = page.replace('      <th data-sort="bench_time" class="num">Bench s</th>\n', "")
    page = page.replace('      <td class="num">${seconds(c.elapsed_seconds)}</td>\n', "")
    page = page.replace('      <td class="num">${seconds(o.benchmark.elapsed_seconds)}</td>\n', "")
    page = page.replace(
        '<th data-sort="cases" class="num">P/F/S/T</th>',
        '<th scope="colgroup" colspan="3" class="group-heading">Test</th>',
    )
    page = page.replace(
        '<td class="num">${c.passed ?? 0}/${c.failed ?? 0}/${c.skipped ?? 0}/${c.torch_musa ?? 0}</td>',
        '<td class="num">${c.passed ?? 0}</td>\n'
        '      <td class="num">${c.failed ?? 0}</td>\n'
        '      <td class="num">${c.skipped ?? 0}</td>',
    )
    page = page.replace('      <th data-sort="total_time" class="num">Total s</th>\n', "")
    page = page.replace(
        '<th data-sort="reference">Reference</th>',
        column_heading(
            "reference",
            "Reference",
            "Lists the implementations that were the fastest comparable baseline for at least "
            "one passed case. A dash means no passed case had a comparable baseline. "
            "<code>flaggems</code> is FlagGems’ Triton kernel, <code>torch</code> is eager PyTorch, "
            "<code>torch-compile</code> is the compiled reference, and other <code>torch-*</code> "
            "tags identify PyTorch implementations.",
        )
        + "\n      "
        + column_heading(
            "total_time",
            "Elapsed",
            "Combined wall-clock time of the test and benchmark processes, including compilation. "
            "A dash means at least one of the two timings is missing.",
            numeric=True,
        ),
    )
    start, end = page.index("const badge = "), page.index("function ratioCell(")
    page = page[:start] + page[end:]
    start, end = page.index("function ratioCell("), page.index("const state = ")
    page = (
        page[:start]
        + """function speedupDisplay(operator, metric) {
  const failure = EVALUATION_FAILURE_LABELS[operator.result];
  const value = operator.benchmark[metric];
  const color = RESULT_CATEGORIES[operator.categories[metric]].color;
  return [failure || (Number.isFinite(value) ? `${value.toFixed(3)}x` : ''), color];
}

function sortSpeedup(operator, metric) {
  if (operator.result in EVALUATION_FAILURE_LABELS) return -1;
  return operator.benchmark[metric] ?? -Infinity;
}

function ratioCell(operator, metric) {
  const [text, color] = speedupDisplay(operator, metric);
  if (!text) return '<td class="num muted">-</td>';
  return `<td class="num"><span class="speedup-value" style="--speedup-color:${color}">${text}</span></td>`;
}

"""
        + page[end:]
    )
    page = page.replace(
        "tags.map((t) => `<code>${esc(t)}</code>`).join(' ')",
        "tags.map((t) => `<div><code>${esc(t)}</code></div>`).join('')",
    )
    start = page.index("<b>Reference</b> names the implementation")
    end = page.index("</p>", start)
    page = (
        page[:start]
        + "<b>Passed</b>, <b>Failed</b>, and <b>Skipped</b> count correctness test cases.\n"
        + page[end:]
    )
    page = page.replace('    <select id="f-correctness"></select>\n', "")
    page = page.replace('    <select id="f-benchmark"></select>\n', "")
    page = page.replace('    <select id="f-overall"></select>\n', "")
    page = page.replace(
        '    <input type="search" id="q" placeholder="search op / family...">\n'
        '    <select id="f-family"></select>',
        '    <label>Family <select id="family"></select></label>\n'
        '    <label>Operator <select id="operator"></select></label>',
    )
    start = page.index('    <button class="pill active" data-quick="all">')
    end = page.index('    <button class="pill" id="reset">', start)
    page = page[:start] + page[end:]
    page = page.replace(
        "    case 'correctness': return ORDER.correctness.indexOf(o.correctness.status);\n", ""
    )
    page = page.replace(
        "    case 'benchmark': return ORDER.benchmark.indexOf(o.benchmark.status);\n", ""
    )
    page = page.replace('      <th data-sort="correctness">Test</th>\n', "")
    page = page.replace('      <th data-sort="benchmark">Benchmark</th>\n', "")
    page = page.replace('      <th data-sort="overall">Overall</th>\n', "")
    page = page.replace(
        '<th data-sort="median" class="num">Median</th>\n'
        '      <th data-sort="min" class="num">Min</th>',
        f'<th scope="colgroup" colspan="{len(SPEEDUP_METRICS)}" class="group-heading">Speedup</th>',
    )
    header_start = page.index("<thead><tr>")
    header_end = page.index("</tr></thead>", header_start)
    first_row = page[header_start:header_end].replace(
        "<th data-sort=", '<th rowspan="2" data-sort='
    )
    test_headings = "\n      ".join(
        f'<th scope="col" data-sort="{key}" class="num">{key.capitalize()}</th>'
        for key in ("passed", "failed", "skipped")
    )
    metric_headings = "\n      ".join(
        column_heading(
            metric,
            label,
            f"{description} Only passed cases with a comparable baseline and valid timings count.",
            numeric=True,
        )
        for metric, (label, description) in SPEEDUP_METRICS.items()
    )
    page = (
        page[:header_start]
        + '<colgroup span="4"></colgroup><colgroup span="3"></colgroup>'
        + f'<colgroup span="{len(SPEEDUP_METRICS)}"></colgroup><colgroup span="2"></colgroup>\n    '
        + first_row
        + f"</tr><tr>\n      {test_headings}\n      {metric_headings}\n    "
        + page[header_end:]
    )
    page = page.replace("    case 'median': return o.benchmark.median_ratio ?? -1;\n", "")
    page = page.replace(
        "case 'min': return o.benchmark.min_ratio ?? -1;",
        "\n    ".join(f"case '{metric}':" for metric in SPEEDUP_METRICS)
        + " return sortSpeedup(o, key);",
    )
    page = page.replace(
        "${ratioCell(o.benchmark.median_ratio)}\n      ${ratioCell(o.benchmark.min_ratio)}",
        "\n      ".join(f"${{ratioCell(o, '{metric}')}}" for metric in SPEEDUP_METRICS),
    )
    page = page.replace(
        "    const base = th.dataset.base || (th.dataset.base = th.textContent.trim());\n"
        "    th.textContent = base + mark;",
        "    const label = th.querySelector('.sort-label') || th;\n"
        "    const base = th.dataset.base || (th.dataset.base = label.textContent.trim());\n"
        "    label.textContent = base + mark;",
    )
    page = page.replace(
        "th.addEventListener('click', () => {\n    const key = th.dataset.sort;",
        "th.addEventListener('click', (event) => {\n"
        "    if (event.target.closest('.column-help')) return;\n"
        "    const key = th.dataset.sort;",
    )
    page = page.replace("      <td>${badge(c.status, CLASS.correctness)}</td>\n", "")
    page = page.replace("      <td>${badge(o.benchmark.status, CLASS.benchmark)}</td>\n", "")
    page = page.replace("      <td>${badge(o.overall, CLASS.overall)}</td>\n", "")
    start, end = page.index("const CLASS = {"), page.index("const esc = ")
    page = (
        page[:start]
        + f"const RESULT_CATEGORIES = {json.dumps(RESULT_CATEGORIES)};\n"
        + f"const EVALUATION_FAILURE_LABELS = {json.dumps(EVALUATION_FAILURE_LABELS)};\n"
        + f"const DEFAULT_SPEEDUP_METRIC = {json.dumps(DEFAULT_SPEEDUP_METRIC)};\n"
        + "const CATEGORY_ORDER = Object.keys(RESULT_CATEGORIES);\n"
        + page[end:]
    )
    start, end = page.index("const state = "), page.index("function sortValue(")
    page = (
        page[:start]
        + """const state = {result:'', metric:'', sort:'result', dir:1, open:new Set()};
function matchesCategory(operator) {
  return !state.result || operator.categories[state.metric] === state.result;
}

function rowVisible(o) {
  return operatorFilters.matches(o.op, o.family) && matchesCategory(o);
}

"""
        + page[end:]
    )
    page = page.replace(
        "case 'overall': return ORDER.overall.indexOf(o.overall);",
        "case 'result': return CATEGORY_ORDER.indexOf(o.category);",
    )
    start = page.index("function buildChrome()")
    end = page.index("document.querySelectorAll('th[data-sort]')", start)
    page = (
        page[:start]
        + """const results = document.getElementById('speedup-results');

function resultMetric(button) {
  return button.closest('[data-metric]')?.dataset.metric ?? DEFAULT_SPEEDUP_METRIC;
}

function buildChrome() {
  const src = DATA.source || {}, env = DATA.environment || {};
  const chips = [
    ['run', DATA.run_id],
    ['commit', (src.git_head || '').slice(0, 9)],
    ['branch', src.git_branch + (src.git_dirty ? ' (dirty)' : '')],
    ['devices', (DATA.devices || []).join(',')],
    ['gpu', env.device_model],
    ['torch', env.torch],
    ['triton', env.triton],
    ['musa', toolkit(env.musa)],
    ['tilelang', env.tilelang],
    ['tilelang commit', env.tilelang_commit],
    ['mtcc commit', env.mtcc_commit]
  ].filter(([, v]) => v !== undefined && v !== null && v !== '');
  const chipsEl = document.getElementById('chips');
  if (chipsEl) chipsEl.innerHTML = chips.map(([k, v]) =>
    `<span class="chip${k === 'branch' && src.git_dirty ? ' dirty' : ''}">${k} <b>${esc(v)}</b></span>`
  ).join('');
  results.addEventListener('click', event => {
    const button = event.target.closest('button[data-category]');
    if (!button) return;
    const metric = resultMetric(button);
    const {category} = button.dataset;
    setCategory(state.metric === metric && state.result === category ? '' : category, metric);
    render();
  });
}

function setCategory(category, metric = '') {
  state.result = category;
  state.metric = category ? metric : '';
  results.querySelectorAll('button[data-category]').forEach(button =>
    button.setAttribute('aria-pressed', String(button.dataset.category === category &&
      (!category || resultMetric(button) === state.metric))));
}

function positionColumnHelp() {
  const panel = document.querySelector('.column-help-content:popover-open');
  if (!panel) return;
  const anchor = panel.previousElementSibling.getBoundingClientRect();
  const gap = 8;
  const maxLeft = window.innerWidth - panel.offsetWidth - gap;
  const maxTop = window.innerHeight - panel.offsetHeight - gap;
  panel.style.left = `${Math.max(gap, Math.min(anchor.left, maxLeft))}px`;
  const top = anchor.bottom + gap <= maxTop ? anchor.bottom + gap : anchor.top - panel.offsetHeight - gap;
  panel.style.top = `${Math.max(gap, Math.min(top, maxTop))}px`;
}

document.querySelectorAll('.column-help-content').forEach(panel =>
  panel.addEventListener('toggle', positionColumnHelp));
window.addEventListener('resize', positionColumnHelp);
window.addEventListener('scroll', positionColumnHelp, true);

__OPERATOR_FILTERS__
const operatorFilters = bindOperatorFilters(DATA.operators.map(o => ({name: o.op, family: o.family})), render);
document.getElementById('reset').addEventListener('click', () => {
  Object.assign(state, {sort:'result', dir:1, open:new Set()});
  operatorFilters.reset();
  setCategory('');
  render();
});
"""
        + page[end:]
    )
    page = page.replace("\n__OPERATOR_FILTERS__\n", "\n" + operator_filter_script())
    page = page.replace(
        "</style>",
        """.panel > table:not(.sub) > thead th:not([data-sort="op"]):not([data-sort="reference"]) {
  width: 1%; white-space: nowrap;
}
.panel > table > thead th[data-sort="family"] { min-width: 9rem; }
.panel > table > thead th[data-sort="commit"] { min-width: 6rem; }
.panel > table > thead th.group-heading { width: auto; text-align: center; cursor: default; }
.panel > table:not(.sub) > tbody > tr.main > td { overflow-wrap: anywhere; }
.panel > table:not(.sub) > tbody > tr.main > td.num { white-space: nowrap; }
tr.detail > td { overflow-wrap: anywhere; }
tr.detail .scroll { contain: inline-size; overflow-x: auto; }
tr.detail pre { white-space: pre-wrap; overflow-wrap: anywhere; }
.column-help button { vertical-align: middle; padding: 0; }
.column-help-content { position: fixed; inset: auto; margin: 0;
  width: min(24rem, calc(100vw - 16px)); max-height: calc(100dvh - 16px); overflow: auto;
  padding: 12px 16px; background: var(--card); color: var(--ink);
  border: 1px solid var(--line); border-radius: 8px; box-shadow: var(--shadow);
  font-weight: 400; line-height: 1.5; white-space: normal; user-select: text; cursor: auto; }
.speedup-value { font-weight: 600; color: color-mix(in srgb, var(--speedup-color) 40%, #111827); }
[data-theme="dark"] .speedup-value { color: color-mix(in srgb, var(--speedup-color) 65%, #cbd5e1); }
.evaluation-date { display: inline-flex; flex-direction: column; font-size: .85em;
  line-height: 1.15; white-space: nowrap; }
.evaluation-date small { font-size: .9em; color: var(--muted); }
</style>""",
        1,
    )
    return page.replace("</style>", RESULT_CSS + "</style>", 1)


def read_evaluation_page(path):
    match = re.search(r"^const DATA = (.*);$", path.read_text(encoding="utf-8"), re.MULTILINE)
    if not match:
        raise ValueError(f"{path}: evaluation data not found")
    return json.loads(match.group(1))


def site_index_template():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "tileops_site", root / "scripts/site/build_site.py"
    )
    site = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(site)
    return site.INDEX


def roofline_path(site_dir, evaluation_path):
    return site_dir / "roofline" / evaluation_path.name


def migrate_evaluation_paths(site_dir, evaluation_path):
    legacy = site_dir / "evaluations"
    for old_path in sorted(legacy.glob("*.html")):
        path = site_dir / EVALUATION_DIRECTORY / old_path.name
        if path.resolve() == evaluation_path.resolve():
            old_path.unlink()
        elif not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            old_path.rename(path)
        roofline = roofline_path(site_dir, path)
        if roofline.is_file():
            page = roofline.read_text(encoding="utf-8")
            old_href = f'href="../{legacy.name}/{path.name}"'
            new_href = f'href="../{EVALUATION_DIRECTORY}/{path.name}"'
            if old_href in page:
                roofline.write_text(page.replace(old_href, new_href), encoding="utf-8")
    if legacy.is_dir() and not any(legacy.iterdir()):
        legacy.rmdir()


def render_roofline(payload, date, home_href, evaluation_href):
    from tileops._perf.profile import find_profile

    operators = []
    devices = {}
    for operator in payload["operators"]:
        rows = operator["benchmark"]["rows"]
        points = []
        for row in rows:
            point = row.get("roofline")
            if not point:
                continue
            device = point["device"]
            if device not in devices:
                profile = find_profile(device) or {}
                devices[device] = {
                    "bandwidth": profile.get("hbm", {}).get("effective"),
                    "peaks": {
                        f"{unit}.{dtype}": values["effective"] * 1e-12
                        for unit in ("cuda_core", "tensor_core")
                        for dtype, values in profile.get(unit, {}).items()
                        if "effective" in values
                    },
                }
            points.append({"name": row["name"].rsplit("::", 1)[-1], **point})
        operators.append(
            {
                "name": operator["op"],
                "family": operator_family(operator["op"]),
                "total": len(rows),
                "points": points,
            }
        )

    return render_roofline_page(
        {"operators": operators, "devices": devices}, date, home_href, evaluation_href
    )


def render_roofline_page(data, date, home_href, evaluation_href):
    data_json = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    fragment = Path(__file__).with_name("roofline.html").read_text(encoding="utf-8")
    style, body = fragment.split("</style>", 1)
    body = body.replace("__OPERATOR_FILTERS__", operator_filter_script()).replace(
        "__DATA__", data_json
    )
    return (
        site_index_template()
        .replace("TileOPs Nightly", "TileOPs Roofline")
        .replace("MUSA correctness and benchmark sweeps, published nightly.", escape(date))
        .replace(
            '<div class="controls">',
            '<div class="controls">' + page_navigation(home_href, evaluation_href, "Evaluation"),
            1,
        )
        .replace("</style>", style.removeprefix("<style>") + "</style>", 1)
        .replace("__BODY__", body)
    )


def metric_visibility(metric):
    return f'data-count-metric="{metric}"{" hidden" if metric != DEFAULT_SPEEDUP_METRIC else ""}'


def metric_switch():
    buttons = "".join(
        f'<button type="button" data-metric="{metric}" '
        f'aria-pressed="{str(metric == DEFAULT_SPEEDUP_METRIC).lower()}">{label}</button>'
        for metric, (label, _) in SPEEDUP_METRICS.items()
    )
    return f'<div id="result-metrics" role="group" aria-label="Speedup metric">{buttons}</div>'


def metric_counts_html(counts, category):
    if category in SHARED_RESULT_CATEGORIES:
        return str(counts[DEFAULT_SPEEDUP_METRIC][category])
    return "".join(
        f"<span {metric_visibility(metric)}>{counts[metric][category]}</span>"
        for metric in SPEEDUP_METRICS
    )


def load_evaluations(site_dir, evaluation_path):
    evaluations = []
    paths = {path.name: path for path in (site_dir / EVALUATION_DIRECTORY).glob("*.html")}
    paths[evaluation_path.name] = evaluation_path
    for path in paths.values():
        try:
            date = datetime.strptime(path.stem, "%Y-%m-%d").date()
        except ValueError:
            continue
        evaluation = read_evaluation_page(path)
        operators = evaluation["operators"]
        if any("categories" not in operator for operator in operators):
            summarize_performance(evaluation)
        commits = {operator["commit"] for operator in operators if "commit" in operator}
        commit = "Mixed" if len(commits) > 1 else next(iter(commits), None) or "—"
        roofline = roofline_path(site_dir, path)
        evaluations.append(
            {
                "date": date,
                "href": path.resolve().relative_to(site_dir.resolve()).as_posix(),
                "roofline": roofline.relative_to(site_dir).as_posix()
                if roofline.is_file()
                else None,
                "total": evaluation["summary"]["ops_total"],
                "commit": commit,
                "counts": result_counts(operators),
                "metrics": {
                    operator["op"]: {
                        metric: (result_category(operator, metric), operator["benchmark"][metric])
                        for metric in SPEEDUP_METRICS
                    }
                    for operator in operators
                },
            }
        )
    evaluations.sort(key=lambda item: item["date"], reverse=True)
    if not evaluations:
        raise ValueError(
            "evaluation output filename must be YYYY-MM-DD.html when updating the index"
        )
    return evaluations


def band_changes(previous, current):
    old_metrics, new_metrics = previous["metrics"], current["metrics"]
    operators = sorted(old_metrics.keys() & new_metrics.keys())
    return {
        metric: [
            (operator, old_metrics[operator][metric], new_metrics[operator][metric])
            for operator in operators
            if old_metrics[operator][metric][0] != new_metrics[operator][metric][0]
        ]
        for metric in SPEEDUP_METRICS
    }


def change_value_cell(result):
    band, ratio = result
    value = "" if band == "red" else ratio
    label = "Failed" if band == "red" else f"{ratio:.3f}x"
    return (
        f'<td class="num result-category" data-value="{value}" '
        f'style="--result-color:{RESULT_CATEGORIES[band]["color"]}">{label}</td>'
    )


def change_row(operator, previous, current):
    old_band, old_ratio = previous
    new_band, new_ratio = current
    if "red" in (old_band, new_band):
        difference = '<td class="num" data-value="">—</td>'
    else:
        delta = new_ratio - old_ratio
        color = "ok" if delta > 0 else "bad"
        difference = f'<td class="num {color}" data-value="{delta}">{delta:+.3g}x</td>'
    return (
        f'<tr><th scope="row">{escape(operator)}</th>{change_value_cell(previous)}'
        f"{change_value_cell(current)}{difference}</tr>"
    )


def render_change(previous, current, changes, home_href):
    headers = "".join(
        f'<th scope="col" aria-sort="{order}"><button type="button">{label}'
        f'<span class="sort-indicator" aria-hidden="true">{mark}</span></button></th>'
        for label, order, mark in (
            ("Operator", "ascending", " ↑"),
            ("Previous", "none", ""),
            ("Current", "none", ""),
            ("Change", "none", ""),
        )
    )
    sections = []
    for metric, (label, _) in SPEEDUP_METRICS.items():
        rows = "".join(change_row(*entry) for entry in changes[metric])
        table = (
            f'<table class="change-table"><thead><tr>{headers}</tr></thead>'
            f"<tbody>{rows}</tbody></table>"
            if rows
            else '<p class="empty">No band changes.</p>'
        )
        sections.append(
            f'<section class="panel" {metric_visibility(metric)} aria-label="{label}">'
            f"{table}</section>"
        )
    return (
        site_index_template()
        .replace("TileOPs Nightly", "TileOPs Change")
        .replace(
            "MUSA correctness and benchmark sweeps, published nightly.",
            f"{previous['date']} → {current['date']}",
        )
        .replace(
            '<div class="controls">',
            f'<div class="controls"><a class="row" href="{escape(home_href)}">Home</a>'
            f"{metric_switch()}",
            1,
        )
        .replace("</style>", RESULT_CSS + METRIC_SWITCH_CSS + CHANGE_SORT_CSS + "</style>", 1)
        .replace("__BODY__", "".join(sections) + METRIC_SWITCH_SCRIPT + CHANGE_SORT_SCRIPT)
    )


def write_changes(index_path, evaluations):
    site_dir = index_path.parent
    band_rank = {band: rank for rank, band in enumerate(RESULT_CATEGORIES)}
    for current, previous in pairwise(evaluations):
        if (current["date"] - previous["date"]).days != 1:
            continue
        path = site_dir / "change" / f"{current['date']}.html"
        path.parent.mkdir(parents=True, exist_ok=True)
        changes = band_changes(previous, current)
        page = render_change(previous, current, changes, os.path.relpath(index_path, path.parent))
        path.write_text(page, encoding="utf-8")
        current["change"] = path.relative_to(site_dir).as_posix()
        counts = {}
        for metric, entries in changes.items():
            improved = sum(band_rank[new[0]] < band_rank[old[0]] for _, old, new in entries)
            counts[metric] = (improved, len(entries) - improved)
        current["change_counts"] = counts


def change_link(evaluation, link_class):
    href = evaluation.get("change")
    if not href:
        return ""
    counts = "".join(
        f"<span {metric_visibility(metric)}>"
        f'<span class="delta up" title="Moved up a band">▲{improved}</span>'
        f'<span class="delta down" title="Moved down a band">▼{worsened}</span></span>'
        for metric, (improved, worsened) in evaluation["change_counts"].items()
    )
    return (
        f'<span class="change-link"><a class="{link_class}" href="{escape(href)}">Change</a>'
        f"{counts}</span>"
    )


def render_index(evaluations):
    def page_links(evaluation, link_class=""):
        links = [
            ("Evaluation", evaluation["href"]),
            ("Roofline", evaluation["roofline"]),
        ]
        anchors = [
            f'<a class="{link_class}" href="{escape(href)}">{label}</a>'
            for label, href in links
            if href
        ]
        return " ".join([*anchors, change_link(evaluation, link_class)])

    rows = []
    for evaluation in evaluations:
        date, counts = evaluation["date"], evaluation["counts"]
        cells = "".join(
            f'<td class="num result-category" style="--result-color:{category["color"]}">'
            f"{metric_counts_html(counts, key)}</td>"
            for key, category in RESULT_CATEGORIES.items()
        )
        rows.append(
            f"<tr><td>{escape(date)}</td><td><code>{escape(evaluation['commit'])}</code></td>"
            f'<td class="num">{evaluation["total"]}</td>'
            f"{cells}"
            f'<td class="page-links">{page_links(evaluation, "row")}</td></tr>'
        )
    headers = "".join(
        f'<th class="num result-category" style="--result-color:{category["color"]}">'
        f"{escape(category['label'])}</th>"
        for category in RESULT_CATEGORIES.values()
    )
    history = (
        '<section class="panel result-history"><h2>History</h2><table><thead><tr>'
        '<th>Date</th><th class="history-commit">Commit</th><th class="num">Operators</th>'
        f"{headers}<th>Pages</th></tr></thead><tbody>{''.join(rows)}</tbody></table></section>"
    )
    latest = evaluations[0]
    cards = "".join(
        f'<div class="card" style="--result-color:{category["color"]}">'
        f'<div class="card-label result-category">{escape(category["label"])}</div>'
        f'<div class="card-value result-category">{metric_counts_html(latest["counts"], key)}</div></div>'
        for key, category in RESULT_CATEGORIES.items()
    )
    body = (
        result_heading(metric_switch())
        + '<section class="cards result-cards" aria-label="Speedup results"><div class="card">'
        f'<div class="card-label">All</div><div class="card-value">{latest["total"]}</div>'
        f"</div>{cards}</section>"
        f'<section class="panel"><h2>Latest evaluation &middot; {escape(latest["date"])}</h2>'
        f'<div class="links">{page_links(latest)}</div></section>' + history + METRIC_SWITCH_SCRIPT
    )
    return (
        site_index_template()
        .replace("__BODY__", body)
        .replace(
            "</style>",
            RESULT_CSS
            + METRIC_SWITCH_CSS
            + f".result-cards {{ grid-template-columns: repeat({len(RESULT_CATEGORIES) + 1}, minmax(0, 1fr)); }}\n"
            "@media (max-width: 1000px) { .result-cards { grid-template-columns: repeat(4, minmax(0, 1fr)); } }\n"
            "@media (max-width: 560px) { .result-cards { grid-template-columns: repeat(2, minmax(0, 1fr)); } }\n"
            ".result-history { overflow-x: auto; }\n"
            ".history-commit { min-width: 6rem; }\n"
            ".change-link { display: inline-flex; align-items: center; white-space: nowrap; }\n"
            ".page-links a + a, .page-links .change-link { margin-left: 10px; }\n</style>",
            1,
        )
    )


def main():
    today = datetime.now().date()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapping", type=Path, nargs="?", default=DEFAULT_ROOT / "collect.json")
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=ROOT / "dist/site" / EVALUATION_DIRECTORY / f"{today.isoformat()}.html",
    )
    parser.add_argument(
        "--overlay",
        type=Path,
        action="append",
        default=[],
        help="additional evaluation directory; later directories take precedence",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=ROOT / "dist/site/index.html",
        help="add or refresh a link in an existing site index",
    )
    args = parser.parse_args()
    if args.results is None:
        dated_results = sorted(
            path
            for path in DEFAULT_ROOT.glob("[0-9]" * 8)
            if path.is_dir() and path.name <= today.strftime("%Y%m%d")
        )
        args.results = (
            dated_results[0] if dated_results else DEFAULT_ROOT / today.strftime("%Y%m%d")
        )
        args.overlay = dated_results[1:] + args.overlay
    site_dir = args.index.parent
    roofline = roofline_path(site_dir, args.output)
    change = site_dir / "change" / args.output.name
    if len({path.resolve() for path in (args.output, roofline, change, args.index)}) != 4:
        parser.error("evaluation, roofline, change and index must be different paths")
    operators = load_results(args.mapping, args.results, args.overlay)
    history = (
        load_history(args.mapping, [args.results, *args.overlay], operators) if args.overlay else {}
    )
    payload = evaluation_payload(operators, history)
    page = render_evaluation(
        payload,
        os.path.relpath(args.index, args.output.parent),
        os.path.relpath(roofline, args.output.parent),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")
    print(f"Wrote {args.output}")
    roofline.parent.mkdir(parents=True, exist_ok=True)
    roofline.write_text(
        render_roofline(
            payload,
            args.output.stem,
            os.path.relpath(args.index, roofline.parent),
            os.path.relpath(args.output, roofline.parent),
        ),
        encoding="utf-8",
    )
    print(f"Wrote {roofline}")
    migrate_evaluation_paths(site_dir, args.output)
    evaluations = load_evaluations(site_dir, args.output)
    write_changes(args.index, evaluations)
    index = render_index(evaluations)
    args.index.write_text(index, encoding="utf-8")
    print(f"Updated {args.index}")


if __name__ == "__main__":
    main()
