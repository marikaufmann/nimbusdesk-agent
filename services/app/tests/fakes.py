import copy
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from app.llm import LLMResult, ToolCallReq, Usage

TOKENS = {"alice": "tok-alice", "anton": "tok-anton", "olga": "tok-olga", "boris": "tok-boris"}


@dataclass
class Step:
    text: str = ""
    calls: list = field(default_factory=list)
    error: Exception | None = None
    wait_for_cancel: bool = False
    block: threading.Event | None = None
    started: threading.Event | None = None
    sleep: float = 0.0


class ScriptedLLM:
    model = "scripted-model"

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls: list[list[dict]] = []

    def complete(self, messages, tools, *, max_tokens, temperature, extra_body, on_text, cancel, deadline,
                 max_retries=2):
        self.calls.append(copy.deepcopy(messages))
        step = self.steps.pop(0)
        if callable(step):
            step = step(messages)
        if step.started is not None:
            step.started.set()
        if step.block is not None:
            step.block.wait(10)
        if step.sleep:
            time.sleep(step.sleep)
        if step.wait_for_cancel:
            on_text("начало ответа")
            cancel.wait(10)
            cancel.check()
        mid = len(step.text) // 2
        for piece in (step.text[:mid], step.text[mid:]):
            if piece:
                cancel.check()
                on_text(piece)
        if step.error is not None:
            raise step.error
        calls = [ToolCallReq(f"call_{len(self.calls)}_{i}", name, args if isinstance(args, str) else json.dumps(args))
                 for i, (name, args) in enumerate(step.calls)]
        prompt = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) // 3
        return LLMResult(step.text, calls, "tool_calls" if calls else "stop",
                         Usage(prompt, max(1, len(step.text) // 3)), 0.01, 0.02)


class FakeDomain:
    def __init__(self, state_file: Path):
        self.state = json.loads(Path(state_file).read_text(encoding="utf-8"))
        self.requests: list[tuple[str, str]] = []
        self.created: list[dict] = []
        self.idem: dict = {}
        self.idem_keys: list[str] = []
        self.lose_response_once = False
        self.fail_503 = 0
        self.fail_always = False
        self.counter = 300
        self.by_token = {v: k for k, v in TOKENS.items()}
        self.identities = {i["user_id"]: i for i in self.state["identities"]}

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def _json(self, status, body, headers=None):
        return httpx.Response(status, json=body, headers=headers or {})

    def _err(self, status, code, message):
        return self._json(status, {"error": {"code": code, "message": message}})

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.requests.append((request.method, path))
        if path.startswith("/_test/"):
            if request.headers.get("x-admin-token") != "adm":
                return self._err(401, "unauthorized", "нужен админский токен")
            if path == "/_test/tickets":
                return self._json(200, {"tickets": self.state["tickets"] + self.created})
            if path == "/_test/faults":
                self.lose_response_once = json.loads(request.content)["type"] == "lost_write_response_once"
            return self._json(200, {})
        if self.fail_always:
            return httpx.Response(503, json={"error": {"code": "service_unavailable", "message": "x"}})
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        user = self.by_token.get(token)
        if user is None:
            return self._err(401, "unauthorized", "Нужен действительный токен")
        ident = self.identities[user]
        if self.fail_503 > 0:
            self.fail_503 -= 1
            return httpx.Response(503, json={"error": {"code": "service_unavailable", "message": "x"}},
                                  headers={"Retry-After": "0"})
        if path == "/v1/account" and request.method == "GET":
            acc = next(a for a in self.state["accounts"] if a["tenant_id"] == ident["tenant_id"])
            return self._json(200, acc)
        if path.startswith("/v1/services/") and path.endswith("/status"):
            service_id = path.split("/")[3]
            if service_id not in ("upload", "auth", "search"):
                return self._err(404, "unknown_service", "Неизвестный сервис")
            acc = next(a for a in self.state["accounts"] if a["tenant_id"] == ident["tenant_id"])
            st = next(s for s in self.state["service_statuses"]
                      if s["service_id"] == service_id and s["region"] == acc["region"])
            return self._json(200, st)
        if path.startswith("/v1/tickets/") and request.method == "GET":
            tid = path.split("/")[3]
            tickets = self.state["tickets"] + self.created
            t = next((x for x in tickets if x["ticket_id"] == tid), None)
            if t is None or t["tenant_id"] != ident["tenant_id"] or (
                    ident["role"] != "operator" and t["user_id"] != user):
                return self._err(404, "ticket_not_found", "Обращение не найдено или недоступно")
            return self._json(200, t)
        if path == "/v1/tickets" and request.method == "POST":
            key = request.headers.get("idempotency-key")
            self.idem_keys.append(key)
            body = json.loads(request.content)
            if not key:
                return self._err(400, "idempotency_key_required", "нужен ключ")
            known = self.idem.get((user, key))
            if known is not None:
                if known[0] != body:
                    return self._err(409, "idempotency_key_conflict", "другой ключ")
                return self._json(200, known[1], {"Idempotent-Replay": "true"})
            self.counter += 1
            ticket = {"ticket_id": f"T{self.counter}", "user_id": user, "tenant_id": ident["tenant_id"],
                      "status": "open", **body}
            self.created.append(ticket)
            self.idem[(user, key)] = (body, ticket)
            if self.lose_response_once:
                self.lose_response_once = False
                raise httpx.RemoteProtocolError("peer closed connection without response")
            return self._json(201, ticket)
        return self._err(404, "not_found", "Не найдено")
