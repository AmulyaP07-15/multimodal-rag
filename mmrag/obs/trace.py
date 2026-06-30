"""Lightweight, OTel-shaped tracing with no collector to run.

A trace is a tree of spans for one unit of work (one query). Each span records
name, duration, parent, and free-form attrs. When the outermost span closes, the
whole trace is handed to an exporter (JSONL by default). The span schema matches
OpenTelemetry's shape (trace_id / span_id / parent_id / attributes), so swapping
in a real OTel SpanExporter later is a drop-in change at the exporter, not the
call sites.

Usage:
    tracer = Tracer(JSONLExporter("traces.jsonl"))
    with tracer.span("retrieve", k=8) as attrs:
        with tracer.span("index_search"):
            ...
        attrs["n_hits"] = len(hits)
"""
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager


class JSONLExporter:
    """One JSON object per trace, appended to a file. Greppable and analyzable."""
    def __init__(self, path: str):
        self.path = path
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        open(self.path, "w").close()  # truncate at start of a run

    def export(self, trace: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(trace) + "\n")


class ConsoleExporter:
    """Pretty span tree to stdout, for eyeballing a run."""
    def export(self, trace: dict) -> None:
        spans = trace["spans"]
        kids: dict = {}
        for s in spans:
            kids.setdefault(s["parent_id"], []).append(s)

        def show(pid, depth):
            for s in sorted(kids.get(pid, []), key=lambda x: x["start_ms"]):
                a = " ".join(f"{k}={v}" for k, v in s.get("attrs", {}).items())
                print(f"{'  ' * depth}{s['name']}  {s['duration_ms']:.1f}ms  {a}".rstrip())
                show(s["span_id"], depth + 1)

        show(None, 0)


class MultiExporter:
    def __init__(self, *exporters):
        self.exporters = exporters

    def export(self, trace: dict) -> None:
        for e in self.exporters:
            e.export(trace)


class Tracer:
    def __init__(self, exporter=None):
        self.exporter = exporter
        self._local = threading.local()

    def _stack(self):
        if not hasattr(self._local, "stack"):
            self._local.stack, self._local.buf = [], []
        return self._local.stack

    @contextmanager
    def span(self, name: str, **attrs):
        stack = self._stack()
        parent = stack[-1] if stack else None
        trace_id = parent["trace_id"] if parent else uuid.uuid4().hex
        s = {
            "trace_id": trace_id,
            "span_id": uuid.uuid4().hex,
            "parent_id": parent["span_id"] if parent else None,
            "name": name,
            "attrs": dict(attrs),
            "start_ms": time.time() * 1000,
        }
        t0 = time.perf_counter()
        stack.append(s)
        self._local.buf.append(s)
        try:
            yield s["attrs"]            # caller mutates this dict to add attributes
        finally:
            s["duration_ms"] = (time.perf_counter() - t0) * 1000
            stack.pop()
            if not stack:               # root closed: flush the whole trace
                trace = {"trace_id": trace_id, "spans": self._local.buf}
                self._local.buf = []
                if self.exporter:
                    self.exporter.export(trace)


class NoopTracer:
    """Default when tracing is off. Same interface, does nothing."""
    @contextmanager
    def span(self, name: str, **attrs):
        yield {}
