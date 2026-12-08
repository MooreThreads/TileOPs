# Timeline trace API

The public tracing API is the singleton `trace` exported by
[`src/tileops/trace/api.py`](../../src/tileops/trace/api.py). The companion
[timeline guide](../perf/trace-timeline.md) contains a complete kernel example.

Tracing has three build/runtime rules:

- markers are present in the source even when tracing is disabled;
- `trace.finalize()` lowers markers for a traced build and strips them from an
  untraced build;
- a cached builder must include the traced/untraced choice in its cache key.

## Switch

<a id="tileops.trace.api._Trace.enabled"></a>
`trace.enabled` reports whether tracing is enabled for the current process.

<a id="tileops.trace.api._Trace.output"></a>
`trace.output` is the output directory used for dumped artifacts.

<a id="tileops.trace.api._Trace.enable"></a>
`trace.enable(output="debug")` enables tracing and selects the output directory.

<a id="tileops.trace.api._Trace.disable"></a>
`trace.disable()` disables tracing for subsequent builds.

## Annotate a kernel

<a id="tileops.trace.api._Trace.group"></a>
`trace.group(name, lead)` groups markers and selects the writer thread.

<a id="tileops.trace.api._Trace.range"></a>
`trace.range(name, lane="main", payload=None)` measures a scoped interval.

<a id="tileops.trace.api._Trace.range_start"></a>
`trace.range_start(name, lane="main", payload=None)` opens an interval explicitly.

<a id="tileops.trace.api._Trace.range_end"></a>
`trace.range_end(token)` closes an interval opened by `range_start`.

<a id="tileops.trace.api._Trace.record"></a>
`trace.record(name, payload=None, lane="main")` emits an instant event.

<a id="tileops.trace.api._Trace.dag"></a>
`trace.dag(src_name, dst_name)` declares a dependency arrow in the rendered timeline.

## Build and run

<a id="tileops.trace.api._Trace.out_idx"></a>
`trace.out_idx(n_outputs, traced=None)` returns the output indices for a JIT
builder, adding the trailing trace buffer when the build is traced.

<a id="tileops.trace.api._Trace.finalize"></a>
`trace.finalize(primfunc, traced=None, max_events=...)` lowers or strips the
markers and returns the callable primitive function.

<a id="tileops.trace.api._Trace.lower"></a>
`trace.lower(primfunc, max_events=...)` explicitly lowers markers.

<a id="tileops.trace.api._Trace.strip"></a>
`trace.strip(primfunc)` explicitly strips markers.

<a id="tileops.trace.api._Trace.run"></a>
`trace.run(compiled, inputs, stem=...)` executes a compiled kernel, writes a
timeline when tracing is enabled, and returns the real outputs.

<a id="tileops.trace.api._Trace.decode"></a>
`trace.decode(compiled, slots)` decodes the device-side trace buffer.

<a id="tileops.trace.api._Trace.dump"></a>
`trace.dump(events, compiled, stem=...)` writes decoded events as an artifact.

<a id="tileops.trace.api._Trace.export_html"></a>
`trace.export_html(events, path, compiled=...)` renders events as a standalone
Plotly HTML timeline.
