#!/usr/bin/env python3
"""Render a supplied operator status record as a self-contained HTML page.

Usage:
    python status_page.py <run-record.json> --output operator_status.html

The page carries its data inline, so it opens from ``file://`` and needs no
server, no network, and no external assets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TEMPLATE = """<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TileOPs Status</title>
<script>
(function () {
  var saved = null;
  try { saved = localStorage.getItem('tileops-theme'); } catch (error) {}
  document.documentElement.setAttribute('data-theme', saved === 'light' ? 'light' : 'dark');
})();
</script>
<style>
:root { color-scheme: light; --bg: #eef3f9; --card: #fff; --ink: #1f2933;
  --muted: #64748b; --line: #dce5f0; --panel: #f1f5f9; --accent: #2563eb; --hover: #f8fafc;
  --code: #eef2f7; --edge: #cbd5e1; --shadow: 0 5px 18px #1a233312; --ok-bg: #dcfce7;
  --ok-fg: #15803d; --warn-bg: #fef3c7; --warn-fg: #92400e; --bad-bg: #fee2e2;
  --bad-fg: #b91c1c; --neutral-bg: #e2e8f0; --neutral-fg: #4b5563; --info-bg: #dbeafe;
  --info-fg: #1e40af; }
[data-theme="dark"] { color-scheme: dark; --bg: #0d1117; --card: #161b22; --ink: #e6edf3;
  --muted: #8b949e; --line: #30363d; --panel: #1c2128; --accent: #58a6ff; --hover: #1c2128;
  --code: #1c2128; --edge: #30363d; --shadow: none; --ok-bg: #12261e; --ok-fg: #3fb950;
  --warn-bg: #2d2412; --warn-fg: #d29922; --bad-bg: #2d1418; --bad-fg: #f85149;
  --neutral-bg: #21262d; --neutral-fg: #8b949e; --info-bg: #0d2237; --info-fg: #58a6ff; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.45 Helvetica, Arial, sans-serif; }
main { max-width: 1460px; margin: 0 auto; padding: 36px 28px 60px; }
h1 { margin: 0 0 6px; font-size: 30px; }
.subtitle { color: var(--muted); margin: 0 0 18px; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 24px; }
.chip { background: var(--card); border: 1px solid var(--line); border-radius: 999px;
  padding: 4px 12px; font-size: 12px; color: var(--muted); }
.chip b { color: var(--ink); font-weight: 600; }
.chip.dirty { border-color: var(--bad-fg); background: var(--bad-bg); color: var(--bad-fg); }
.cards { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 14px; margin: 0 0 8px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  box-shadow: var(--shadow); padding: 16px 18px; text-align: left; }
button.card { cursor: pointer; font: inherit; }
button.card:hover { border-color: var(--accent); }
.card-label { color: var(--muted); font-size: 13px; }
.card-value { font-size: 26px; font-weight: 700; margin-top: 4px; }
.card-value.bad { color: var(--bad-fg); }
.card-value.ok { color: var(--ok-fg); }
.card-note { color: var(--muted); font-size: 11px; margin-top: 6px; }
/* the status page has no history table */
.delta { font-size: 11px; margin-left: 6px; font-weight: 600; }
.delta.up { color: var(--ok-fg); }
.delta.down { color: var(--bad-fg); }
.delta.flat { color: var(--muted); font-weight: 400; }
.panel { background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  box-shadow: var(--shadow); padding: 20px; margin-top: 18px; overflow-x: auto; }
.panel h2 { margin: 0 0 14px; font-size: 19px; }
.dist { display: grid; grid-template-columns: 130px 1fr; gap: 10px 16px; align-items: center; }
.dist-label { color: var(--muted); font-size: 13px; }
.bar { display: flex; height: 22px; border-radius: 6px; overflow: hidden; background: var(--neutral-bg); }
.seg { display: flex; align-items: center; justify-content: center; font-size: 11px;
  color: #fff; white-space: nowrap; overflow: hidden; }
.legend { display: grid; grid-template-columns: 130px 1fr; gap: 7px 16px;
  margin-top: 16px; font-size: 12px; color: var(--muted); }
.legend-label { color: var(--ink); font-weight: 600; }
.legend-items { display: flex; flex-wrap: wrap; gap: 6px 16px; }
.legend-items span { display: inline-flex; align-items: center; gap: 5px; }
.dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
.badge { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 12px;
  font-weight: 600; white-space: nowrap; }
/* Scoped to .badge on purpose: a summary card's value carries the same ok/bad
   class for its text colour, and a bare rule painted the badge background onto
   it as well. */
.badge.ok { background: var(--ok-bg); color: var(--ok-fg); }
.badge.warn { background: var(--warn-bg); color: var(--warn-fg); }
.badge.bad { background: var(--bad-bg); color: var(--bad-fg); }
.badge.neutral { background: var(--neutral-bg); color: var(--neutral-fg); }
.badge.info { background: var(--info-bg); color: var(--info-fg); }
.filters { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; }
input[type=search], select { font: inherit; font-size: 13px; padding: 6px 10px;
  border: 1px solid var(--edge); border-radius: 8px; background: var(--card); color: var(--ink); }
input[type=search] { min-width: 240px; }
.pill { border: 1px solid var(--edge); background: var(--card); border-radius: 999px;
  padding: 5px 12px; font-size: 13px; cursor: pointer; color: var(--muted); }
.pill.active { background: var(--accent); border-color: var(--accent); color: #fff; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: left; }
th { background: var(--panel); color: var(--muted); cursor: pointer;
  user-select: none; white-space: nowrap; }
th.sorted { color: var(--ink); }
tbody tr.main { cursor: pointer; }
tbody tr.main:hover { background: var(--hover); }
tbody tr.open { background: var(--panel); }
/* Tabular figures, not a right edge: the digits still line up down a column,
   and every column starts where its heading does. */
th.num, td.num { font-variant-numeric: tabular-nums; }
.op { font-weight: 600; }
.muted { color: var(--muted); }
.r-ok { color: var(--ok-fg); font-weight: 600; }
.r-warn { color: var(--warn-fg); font-weight: 600; }
.r-bad { color: var(--bad-fg); font-weight: 600; }
tr.detail > td { background: var(--hover); padding: 0 12px 18px; }
.detail-meta { color: var(--muted); font-size: 12px; margin-bottom: 12px; line-height: 1.7; }
.detail-meta code { background: var(--code); padding: 1px 6px; border-radius: 4px;
  color: var(--ink); }
table.sub { font-size: 12px; }
table.sub th { background: var(--code); cursor: default; }
.empty { color: var(--muted); padding: 20px 0; text-align: center; }
.count { color: var(--muted); font-size: 13px; margin: 12px 0 0; }
.note { color: var(--muted); font-size: 12px; margin-top: 26px; line-height: 1.8; }
.note code { background: var(--code); padding: 1px 6px; border-radius: 4px; }
.nav { margin: 0; }
.nav a { display: inline-block; font-size: 13px; padding: 6px 14px; font-weight: 600;
  text-decoration: none; background: var(--card); color: var(--muted);
  border: 1px solid var(--line); border-radius: 999px; }
.nav a:hover { color: var(--ink); border-color: var(--accent); }
.pagehead { display: flex; align-items: center; justify-content: space-between;
  gap: 16px; flex-wrap: wrap; margin: 0 0 6px; }
.pagehead h1 { margin: 0; }
.controls { display: flex; align-items: center; gap: 10px; }
.theme { font: inherit; font-size: 13px; padding: 6px 14px; cursor: pointer;
  background: var(--card); color: var(--muted); border: 1px solid var(--line);
  border-radius: 999px; }
.theme:hover { color: var(--ink); border-color: var(--accent); }
@media (max-width: 1000px) { .cards { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .dist, .legend { grid-template-columns: 1fr; } }
</style>
</head>
<body><main>
<div class="pagehead">
<h1>TileOPs Status</h1>
<div class="controls">__NAV__<button class="theme" id="theme-toggle" type="button">Light</button></div>
</div>
<p class="subtitle">Generated <b>__GENERATED__</b> from <code>operator_status.json</code></p>
<div class="chips" id="chips"></div>

<section class="cards" id="cards"></section>

<section class="panel"><h2>Result distribution</h2><div class="dist" id="dist"></div>
<div class="legend" id="legend"></div></section>

<section class="panel">
  <h2>Operators</h2>
  <div class="filters">
    <input type="search" id="q" placeholder="search op / family...">
    <select id="f-family"></select>
    <select id="f-correctness"></select>
    <select id="f-benchmark"></select>
    <select id="f-overall"></select>
    <button class="pill active" data-quick="all">All</button>
    <button class="pill" data-quick="attention">Needs attention</button>
    <button class="pill" data-quick="correctness">Test issues</button>
    <button class="pill" data-quick="perf">Below perf gate</button>
    <button class="pill" data-quick="ok">Fully supported</button>
    <button class="pill" id="reset">Reset</button>
  </div>
  <table>
    <thead><tr>
      <th data-sort="op">Op</th>
      <th data-sort="family">Family</th>
      <th data-sort="correctness">Test</th>
      <th data-sort="cases" class="num">P/F/S/T</th>
      <th data-sort="test_time" class="num">Test s</th>
      <th data-sort="benchmark">Benchmark</th>
      <th data-sort="bench_time" class="num">Bench s</th>
      <th data-sort="total_time" class="num">Total s</th>
      <th data-sort="median" class="num">Median</th>
      <th data-sort="min" class="num">Min</th>
      <th data-sort="reference">Reference</th>
      <th data-sort="overall">Overall</th>
    </tr></thead>
    <tbody id="tbody"></tbody>
  </table>
  <p class="count" id="count"></p>
</section>

<p class="note">
Click any row to expand its per-case benchmark detail. This page is generated from the supplied status record
and must not be edited by hand.<br>
<b>Reference</b> names the implementation each ratio is a ratio against, taken
from the rows that produced it: <code>flaggems</code> is FlagGems' Triton
kernel, <code>torch</code> is torch eager, <code>torch-compile</code> is that
same reference through inductor, and the other <code>torch-*</code> tags are
torch's own library kernels. A dash means no row recorded a baseline, so the
operator has no ratio to read.<br>
<b>P/F/S/T</b> is passed / failed / skipped / torch_musa-skipped cases.
<b>Test s</b> is the wall time of the operator's own test process;
<b>Bench s</b> is the wall time of its benchmark process, compilation included;
<b>Total s</b> is their sum.
</p>
</main>
<script>
const DATA = __DATA__;

const CLASS = {
  correctness: {supported:'ok', partial:'warn', failed:'bad', skipped:'neutral',
    no_cases:'neutral', spec_only:'neutral', not_run:'neutral'},
  benchmark: {meets_80:'ok', below_80:'warn', failed:'bad', incomplete:'warn',
    timeout:'bad', no_comparable_reference:'neutral', not_run:'neutral'},
  overall: {supported:'ok', correct_only:'warn', partial:'warn', unsupported:'bad',
    spec_only:'neutral', not_run:'neutral'}
};
const ORDER = {
  correctness: ['supported','partial','failed','skipped','no_cases','spec_only','not_run'],
  benchmark: ['meets_80','below_80','failed','incomplete','timeout',
    'no_comparable_reference','not_run'],
  overall: ['supported','correct_only','partial','unsupported','spec_only','not_run']
};
const SEG = {ok:'#22c55e', warn:'#f59e0b', bad:'#ef4444', neutral:'#94a3b8'};
const ATTENTION = ['unsupported','partial','correct_only'];
const needsAttention = (o) => ATTENTION.includes(o.overall) &&
  !(o.overall === 'correct_only' && o.benchmark.status === 'no_comparable_reference');
const esc = (s) => String(s ?? '').replace(/[&<>"]/g,
  (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

function toolkit(value) {
  // torch packs the MUSA toolkit version into five digits: 50200 is 5.2.0.
  // Records written before that was decoded still carry the packed form.
  return typeof value === 'string' && /^\d{5}$/.test(value)
    ? `${value[0]}.${parseInt(value.slice(1, 3), 10)}.${parseInt(value.slice(3), 10)}`
    : value;
}

const badge = (value, map) =>
  value ? `<span class="badge ${map[value] || 'neutral'}">${esc(value)}</span>` : '';

function ratioCell(ratio) {
  if (ratio === null || ratio === undefined) return '<td class="num muted">-</td>';
  const cls = ratio >= 1 ? 'r-ok' : ratio < 0.6 ? 'r-bad' : ratio < 0.8 ? 'r-warn' : '';
  return `<td class="num ${cls}">${ratio.toFixed(3)}x</td>`;
}

const state = {q:'', family:'', correctness:'', benchmark:'', overall:'',
  quick:'all', sort:'overall', dir:1, open:new Set()};

function rowVisible(o) {
  const q = state.q;
  if (q && !o.op.toLowerCase().includes(q) && !(o.family || '').toLowerCase().includes(q))
    return false;
  if (state.family && o.family !== state.family) return false;
  if (state.correctness && o.correctness.status !== state.correctness) return false;
  if (state.benchmark && o.benchmark.status !== state.benchmark) return false;
  if (state.overall && o.overall !== state.overall) return false;
  if (state.quick === 'attention' && !needsAttention(o)) return false;
  if (state.quick === 'correctness'
      && !['failed','partial','no_cases'].includes(o.correctness.status)) return false;
  if (state.quick === 'perf'
      && !['below_80','failed','incomplete','timeout'].includes(o.benchmark.status))
    return false;
  if (state.quick === 'ok' && o.overall !== 'supported') return false;
  return true;
}

function sortValue(o, key) {
  switch (key) {
    case 'op': return o.op.toLowerCase();
    case 'family': return o.family || '';
    case 'correctness': return ORDER.correctness.indexOf(o.correctness.status);
    case 'cases': return o.correctness.cases_total;
    case 'test_time': return o.correctness.elapsed_seconds ?? -1;
    case 'benchmark': return ORDER.benchmark.indexOf(o.benchmark.status);
    case 'bench_time': return o.benchmark.elapsed_seconds ?? -1;
    case 'total_time':
      return (o.correctness.elapsed_seconds ?? 0) + (o.benchmark.elapsed_seconds ?? 0);
    case 'median': return o.benchmark.median_ratio ?? -1;
    case 'min': return o.benchmark.min_ratio ?? -1;
    case 'reference': return (o.benchmark.baselines || []).join(',');
    case 'overall': return ORDER.overall.indexOf(o.overall);
  }
  return '';
}

function refCell(tags) {
  if (!tags || !tags.length) return '<td class="muted">-</td>';
  return '<td>' + tags.map((t) => `<code>${esc(t)}</code>`).join(' ') + '</td>';
}

const DTYPE_LABEL = {float16:'f16', bfloat16:'bf16', float32:'f32', float64:'f64'};
const DTYPE_SUFFIX = /-(float16|bfloat16|float32|float64|bool|u?int\d+)$/;

function workloadOf(name) {
  const match = String(name ?? '').match(/\[(.*)\]/);
  const id = match ? match[1] : String(name ?? '');
  return id.replace(DTYPE_SUFFIX, '');
}

function dtypeOf(row) {
  const fromName = (String(row.name ?? '').match(
    /-(float16|bfloat16|float32|float64|bool|u?int\d+)\]$/) || [])[1];
  const dtype = row.dtype || fromName || '';
  return DTYPE_LABEL[dtype] || dtype || '-';
}

function alternativesOf(row) {
  const alternatives = Object.entries(row.alternatives || {}).filter(
    ([, value]) => value && value.device_busy_ms != null);
  if (!alternatives.length && row.baseline_tag && row.baseline_device_busy_ms != null) {
    return [[row.baseline_tag, {
      device_busy_ms: row.baseline_device_busy_ms,
      ratio: row.ratio,
    }]];
  }
  return alternatives;
}

function ms(value) {
  return value == null ? '-' : Number(value).toFixed(4);
}

function seconds(value) {
  if (value == null) return '-';
  return Number(value) >= 60 ? `${(Number(value) / 60).toFixed(1)}m` : `${Number(value).toFixed(1)}s`;
}

function inputsHtml(inputs) {
  const groups = new Map();
  for (const [name, shape] of Object.entries(inputs || {})) {
    const key = JSON.stringify(shape);
    const group = groups.get(key) || {shape, names: []};
    group.names.push(name);
    groups.set(key, group);
  }
  return [...groups.values()].map(({shape, names}) =>
    `<div><code>${names.map(esc).join(', ')}</code>: ` +
    `[${shape.map(esc).join(', ')}]</div>`).join('');
}

function signatureHtml(o) {
  return Object.entries((o.signature || {}).inputs || {})
    .map(([name, shape]) => `<code>${esc(name)}: ${esc(shape)}</code>`)
    .join(' &middot; ');
}

function detailHtml(o) {
  const c = o.correctness, b = o.benchmark;
  let body;
  if (b.rows && b.rows.length) {
    body = '<table class="sub"><thead><tr>' +
      '<th>Workload</th><th>Inputs</th><th>dtype</th>' +
      '<th class="num">Ratio<br><small>alt / ours</small></th>' +
      '<th class="num">Device time<br><small>ms</small></th>' +
      '<th>Alternatives<br><small>name ms</small></th>' +
      '<th class="num">Throughput<br><small>TFLOP/s</small></th>' +
      '<th class="num">SOL<br><small>of ceiling</small></th>' +
      '<th>Bound<br><small>by</small></th></tr></thead><tbody>' +
      b.rows.map((r) => {
        const alternatives = alternativesOf(r);
        const times = alternatives.map(([tag, value]) =>
          `<div><code>${esc(tag)}</code> ${ms(value.device_busy_ms)}</div>`).join('');
        const noReference = r.baseline_status === 'no_comparable_reference';
        const ratio = r.ratio == null ? (noReference ? 'not comparable' : '-') : `${Number(r.ratio).toFixed(2)}x`;
        const ratioReason = noReference ? (r.baseline_reason || '') : '';
        const throughput = r.tflops == null ? '-' : Number(r.tflops).toFixed(3);
        const sol = r.sol ? `${Math.round(r.sol.efficiency * 100)}%` : '-';
        const bound = r.sol && r.sol.bound ? r.sol.bound : '-';
        return `<tr><td>${esc(workloadOf(r.name))}</td>` +
          `<td>${inputsHtml(r.inputs) || '-'}</td>` +
          `<td>${esc(dtypeOf(r))}</td>` +
          `<td class="num" title="${esc(ratioReason)}">${esc(ratio)}</td>` +
          `<td class="num">${ms(r.tileops_device_busy_ms)}</td>` +
          `<td>${times || '-'}</td>` +
          `<td class="num">${throughput}</td>` +
          `<td class="num">${sol}</td>` +
          `<td>${esc(bound)}</td></tr>`;
      }).join('') +
      '</tbody></table>';
  } else {
    body = '<p class="empty">no benchmark rows recorded</p>';
  }
  return `<div class="detail-meta">
      ${signatureHtml(o) ? signatureHtml(o) + '<br>' : ''}
      test: <code>${esc(c.evidence || '-')}</code>
        (${seconds(c.elapsed_seconds)}) &middot;
      benchmark: <code>${esc(b.reason || '-')}</code>
        (${seconds(b.elapsed_seconds)}) &middot;
      comparable rows: <code>${b.comparable_rows}</code> &middot;
      timing: <code>${esc((b.timing_methods || []).join(', ') || '-')}</code><br>
      test: <code>${esc(o.source.test || '-')}</code> &middot;
      bench: <code>${esc(o.source.bench || '-')}</code>
    </div>${body}`;
}

function render() {
  const rows = DATA.operators.filter(rowVisible).sort((a, b) => {
    const x = sortValue(a, state.sort), y = sortValue(b, state.sort);
    if (x < y) return -state.dir;
    if (x > y) return state.dir;
    return a.op.localeCompare(b.op);
  });
  let html = '';
  for (const o of rows) {
    const open = state.open.has(o.op);
    const c = o.correctness;
    html += `<tr class="main${open ? ' open' : ''}" data-op="${esc(o.op)}">
      <td class="op">${esc(o.op)}</td>
      <td class="muted">${esc(o.family)}</td>
      <td>${badge(c.status, CLASS.correctness)}</td>
      <td class="num">${c.passed ?? 0}/${c.failed ?? 0}/${c.skipped ?? 0}/${c.torch_musa ?? 0}</td>
      <td class="num">${seconds(c.elapsed_seconds)}</td>
      <td>${badge(o.benchmark.status, CLASS.benchmark)}</td>
      <td class="num">${seconds(o.benchmark.elapsed_seconds)}</td>
      <td class="num">${seconds(
        (c.elapsed_seconds ?? 0) + (o.benchmark.elapsed_seconds ?? 0))}</td>
      ${ratioCell(o.benchmark.median_ratio)}
      ${ratioCell(o.benchmark.min_ratio)}
      ${refCell(o.benchmark.baselines)}
      <td>${badge(o.overall, CLASS.overall)}</td>
    </tr>`;
    if (open) html += `<tr class="detail"><td colspan="12">${detailHtml(o)}</td></tr>`;
  }
  document.getElementById('tbody').innerHTML =
    html || '<tr><td colspan="12" class="empty">no operator matches the filters</td></tr>';
  document.getElementById('count').textContent =
    `showing ${rows.length} of ${DATA.operators.length} operators`;
  document.querySelectorAll('th[data-sort]').forEach((th) => {
    th.classList.toggle('sorted', th.dataset.sort === state.sort);
    const mark = th.dataset.sort === state.sort ? (state.dir > 0 ? ' \\u2191' : ' \\u2193') : '';
    const base = th.dataset.base || (th.dataset.base = th.textContent.trim());
    th.textContent = base + mark;
  });
}

function buildChrome() {
  const s = DATA.summary, src = DATA.source, env = DATA.environment || {};
  const chips = [
    ['run', DATA.run_id],
    ...(DATA.benchmark_run_id && DATA.benchmark_run_id !== DATA.run_id
      ? [['bench run', DATA.benchmark_run_id]] : []),
    ['commit', (src.git_head || '').slice(0, 9)],
    ['branch', src.git_branch + (src.git_dirty ? ' (dirty)' : '')],
    ['tier', src.marker],
    ['devices', (DATA.devices || []).join(',')],
    ['gpu', env.device_model],
    ['torch', env.torch],
    ['triton', env.triton],
    ['musa', toolkit(env.musa)],
    ['tilelang', env.tilelang],
    ['tilelang commit', env.tilelang_commit],
    ['mtcc commit', env.mtcc_commit]
  ].filter(([, v]) => v !== undefined && v !== null && v !== '');
  document.getElementById('chips').innerHTML = chips.map(([k, v]) =>
    `<span class="chip${k === 'branch' && src.git_dirty ? ' dirty' : ''}">${k} <b>${esc(v)}</b></span>`
  ).join('');

  const attention = DATA.operators.filter(needsAttention).length;
  document.getElementById('cards').innerHTML = [
    ['Operators', s.ops_total, '', ''],
    ['Test supported', s.correctness.supported || 0, 'ok', ''],
    ['Benchmark meets 0.8x', s.benchmark.meets_80 || 0, 'ok', ''],
    ['Overall supported', s.overall.supported || 0, 'ok', ''],
    ['Needs attention', attention, 'bad',
      'test not fully passing, or below the 0.8x gate']
  ].map(([label, value, cls, note], i) =>
    `<${i === 4 ? 'button class="card"' : 'div class="card"'}${i === 4 ? ' id="card-attention"' : ''}>
      <div class="card-label">${label}</div>
      <div class="card-value ${cls}">${value}</div>
      ${note ? `<div class="card-note">${note}</div>` : ''}
    </${i === 4 ? 'button' : 'div'}>`
  ).join('');
  const att = document.getElementById('card-attention');
  if (att) att.onclick = () => { state.quick = 'attention'; syncPills(); render(); };

  const dist = document.getElementById('dist');
  dist.innerHTML = Object.keys(ORDER).map((kind) => {
    const counts = s[kind];
    const segs = ORDER[kind].filter((v) => counts[v]).map((v) => {
      const n = counts[v], pct = (n / s.ops_total) * 100;
      return `<div class="seg" style="width:${pct}%;background:${SEG[CLASS[kind][v]]}"
        title="${v}: ${n}">${pct >= 6 ? n : ''}</div>`;
    }).join('');
    return `<div class="dist-label">${kind}</div><div class="bar">${segs}</div>`;
  }).join('');

  document.getElementById('legend').innerHTML = Object.keys(ORDER).map((kind) => {
    const counts = s[kind];
    const items = ORDER[kind].filter((v) => counts[v]).map((v) =>
      `<span><i class="dot" style="background:${SEG[CLASS[kind][v]]}"></i>` +
      `${v} (${counts[v]})</span>`).join('');
    return `<div class="legend-label">${kind}</div>` +
      `<div class="legend-items">${items}</div>`;
  }).join('');

  const fill = (id, values, label) => {
    document.getElementById(id).innerHTML =
      `<option value="">${label}</option>` +
      values.map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join('');
  };
  fill('f-family', [...new Set(DATA.operators.map((o) => o.family))].sort(), 'all families');
  fill('f-correctness', ORDER.correctness.filter((v) => s.correctness[v]), 'any test');
  fill('f-benchmark', ORDER.benchmark.filter((v) => s.benchmark[v]), 'any benchmark');
  fill('f-overall', ORDER.overall.filter((v) => s.overall[v]), 'any overall');
}

function syncPills() {
  document.querySelectorAll('.pill[data-quick]').forEach((p) =>
    p.classList.toggle('active', p.dataset.quick === state.quick));
}

document.getElementById('q').addEventListener('input', (e) => {
  state.q = e.target.value.trim().toLowerCase(); render();
});
for (const id of ['f-family', 'f-correctness', 'f-benchmark', 'f-overall']) {
  document.getElementById(id).addEventListener('change', (e) => {
    state[id.slice(2)] = e.target.value; render();
  });
}
document.querySelectorAll('.pill[data-quick]').forEach((p) =>
  p.addEventListener('click', () => { state.quick = p.dataset.quick; syncPills(); render(); }));
document.getElementById('reset').addEventListener('click', () => {
  Object.assign(state, {q:'', family:'', correctness:'', benchmark:'',
    overall:'', quick:'all', sort:'overall', dir:1, open:new Set()});
  document.getElementById('q').value = '';
  for (const id of ['f-family', 'f-correctness', 'f-benchmark', 'f-overall'])
    document.getElementById(id).value = '';
  syncPills(); render();
});
document.querySelectorAll('th[data-sort]').forEach((th) =>
  th.addEventListener('click', () => {
    const key = th.dataset.sort;
    if (state.sort === key) state.dir = -state.dir;
    else { state.sort = key; state.dir = 1; }
    render();
  }));
document.getElementById('tbody').addEventListener('click', (e) => {
  const tr = e.target.closest('tr.main');
  if (!tr) return;
  const op = tr.dataset.op;
  if (state.open.has(op)) state.open.delete(op); else state.open.add(op);
  render();
});

buildChrome();
render();
</script>
<script>
(function () {
  var root = document.documentElement;
  var button = document.getElementById('theme-toggle');
  function label() {
    button.textContent = root.getAttribute('data-theme') === 'dark' ? 'Light' : 'Dark';
  }
  button.addEventListener('click', function () {
    var dark = root.getAttribute('data-theme') !== 'dark';
    root.setAttribute('data-theme', dark ? 'dark' : 'light');
    try { localStorage.setItem('tileops-theme', dark ? 'dark' : 'light'); } catch (error) {}
    label();
  });
  label();
})();
</script>
</body>
</html>
"""


def render(payload: dict, nav: str = "") -> str:
    """Return the status page as one self-contained HTML document.

    *nav* is markup placed above the title, for when the page is one of several
    on a site. It is empty for a standalone page.
    """
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return (
        TEMPLATE.replace("__DATA__", data)
        .replace("__GENERATED__", payload.get("generated_at", ""))
        .replace("__NAV__", nav)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="path to operator_status.json")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("operator_status.html"),
        help="HTML output path (default: operator_status.html)",
    )
    parser.add_argument(
        "--nav",
        default="",
        help="markup placed above the title, for embedding the page in a site",
    )
    args = parser.parse_args()

    payload = json.loads(args.record.read_text(encoding="utf-8"))
    args.output.write_text(render(payload, args.nav), encoding="utf-8")
    print(f"wrote {args.output} ({args.output.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
