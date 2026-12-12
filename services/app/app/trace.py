from __future__ import annotations

import time
from contextlib import contextmanager


class Trace:
    def __init__(self, name: str, **attrs):
        self.root = self._node(name, attrs)
        self._stack = [self.root]
        self._t0 = time.perf_counter()

    @staticmethod
    def _node(name: str, attrs: dict) -> dict:
        return {"name": name, "start": time.time(), "attrs": dict(attrs), "children": [], "status": "ok"}

    @contextmanager
    def span(self, name: str, **attrs):
        node = self._node(name, attrs)
        self._stack[-1]["children"].append(node)
        self._stack.append(node)
        started = time.perf_counter()
        try:
            yield node
        except BaseException as e:
            node["status"] = "error"
            node["attrs"]["error"] = type(e).__name__
            raise
        finally:
            node["duration_ms"] = round((time.perf_counter() - started) * 1000, 1)
            self._stack.pop()

    def event(self, name: str, **attrs) -> None:
        node = self._node(name, attrs)
        node["duration_ms"] = 0.0
        self._stack[-1]["children"].append(node)

    def finish(self, status: str, **attrs) -> dict:
        self.root["status"] = status
        self.root["attrs"].update(attrs)
        self.root["duration_ms"] = round((time.perf_counter() - self._t0) * 1000, 1)
        return self.root
