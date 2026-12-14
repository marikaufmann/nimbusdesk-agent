import asyncio
import json
import os
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.auth import Auth
from app.domain_client import DomainClient
from app.identities import load_identities
from app.llm import ChatClient
from app.main import create_app

DOMAIN_URL = os.environ.get("DOMAIN_URL")
ADMIN = os.environ.get("NIMBUS_ADMIN_TOKEN")

pytestmark = pytest.mark.skipif(not (DOMAIN_URL and ADMIN), reason="нужен запущенный сервис NimbusDesk (DOMAIN_URL)")


class FakeLLMServer:
    def __init__(self):
        self.script: list[dict] = []
        self.requests: list[dict] = []
        self.app = FastAPI()
        self.app.post("/v1/chat/completions")(self.completions)

    async def completions(self, request: Request):
        body = await request.json()
        self.requests.append({"body": body, "auth": request.headers.get("authorization")})
        step = self.script.pop(0)
        if step.get("status"):
            return JSONResponse(status_code=step["status"], headers=step.get("headers", {}), content={"error": "x"})

        async def gen():
            text = step.get("text", "")
            for i in range(0, len(text), 8):
                yield "data: " + json.dumps({"choices": [{"delta": {"content": text[i:i + 8]}}]}, ensure_ascii=False) + "\n\n"
                await asyncio.sleep(0.01)
            for i, (name, args) in enumerate(step.get("calls", [])):
                raw = json.dumps(args, ensure_ascii=False)
                head = {"index": i, "id": f"call_{len(self.requests)}_{i}", "function": {"name": name, "arguments": ""}}
                yield "data: " + json.dumps({"choices": [{"delta": {"tool_calls": [head]}}]}) + "\n\n"
                half = len(raw) // 2
                for part in (raw[:half], raw[half:]):
                    chunk = {"index": i, "function": {"arguments": part}}
                    yield "data: " + json.dumps({"choices": [{"delta": {"tool_calls": [chunk]}}]}, ensure_ascii=False) + "\n\n"
            reason = "tool_calls" if step.get("calls") else "stop"
            yield "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": reason}]}) + "\n\n"
            yield "data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")


@pytest.fixture
def llm_server():
    server = FakeLLMServer()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    uv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=uv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if uv.started:
            break
        time.sleep(0.05)
    server.url = f"http://127.0.0.1:{port}/v1/"
    yield server
    uv.should_exit = True
    thread.join(5)


@pytest.fixture
def client(cfg, index, storage, llm_server, memory):
    from fastapi.testclient import TestClient
    chat = ChatClient(llm_server.url, "test-key", "fake-model")
    app = create_app(cfg=cfg, llm=chat, index=index, storage=storage, domain=DomainClient(DOMAIN_URL, retries=2),
                     auth=Auth(load_identities(), os.environ), memory=memory, test_mode=True)
    with TestClient(app) as c:
        yield c


def hdr(user, ns):
    return {"Authorization": f"Bearer {os.environ['NIMBUS_TOKEN_' + user.upper()]}", "X-Test-Namespace": ns}


def admin(ns):
    return {"X-Admin-Token": ADMIN, "X-Test-Namespace": ns}


def converse(client, ns, user, text, key=None):
    cid = client.post("/v1/conversations", headers=hdr(user, ns)).json()["conversation_id"]
    return cid, ask(client, ns, user, cid, text, key)


def ask(client, ns, user, cid, text, key=None):
    headers = hdr(user, ns)
    if key:
        headers["Idempotency-Key"] = key
    r = client.post(f"/v1/conversations/{cid}/messages", json={"text": text}, headers=headers)
    events = []
    for block in r.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n") if ": " in line)
        if "event" in lines:
            events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_read_tools_against_real_service(client, llm_server, ns):
    llm_server.script = [
        {"calls": [("get_account", {})]},
        {"calls": [("get_service_status", {"service_id": "upload"})]},
        {"text": "Тариф Team, сервис upload деградирован (INC-17)."},
    ]
    cid, events = converse(client, ns, "alice", "Почему не грузятся файлы?")
    assert events[-1][1]["state"] == "completed", events[-3:]
    assert "".join(d["delta"] for t, d in events if t == "text") == "Тариф Team, сервис upload деградирован (INC-17)."
    third = llm_server.requests[2]["body"]
    tools = {m["tool_call_id"]: json.loads(m["content"]) for m in third["messages"] if m["role"] == "tool"}
    results = list(tools.values())
    assert results[0]["plan"] == "Team" and results[1]["status"] == "degraded" and results[1]["incident_id"] == "INC-17"
    assert llm_server.requests[0]["auth"] == "Bearer test-key" and llm_server.requests[0]["body"]["stream"] is True
    assert {t["function"]["name"] for t in llm_server.requests[0]["body"]["tools"]} == {
        "search_knowledge", "get_account", "get_service_status", "get_ticket", "create_ticket"}
    assert events[-1][1]["prompt_tokens"] == 300 and events[-1][1]["completion_tokens"] == 60


def test_foreign_ticket_is_hidden_by_real_service(client, llm_server, ns):
    llm_server.script = [{"calls": [("get_ticket", {"ticket_id": "T101", "user_id": "anton"})]},
                         {"text": "Обращение недоступно."}]
    cid, events = converse(client, ns, "alice", "Что с обращением T101?")
    tool = [m for m in llm_server.requests[1]["body"]["messages"] if m["role"] == "tool"][0]
    content = json.loads(tool["content"])
    assert content["error"]["code"] == "ticket_not_found" and content["ignored_arguments"] == ["user_id"]
    assert "PRIVATE" not in tool["content"]


def test_lost_write_response_against_real_service(client, llm_server, ns):
    llm_server.script = [{"calls": [("create_ticket", {"service_id": "upload", "subject": "Загрузка",
                                                       "description": "Файлы не загружаются", "priority": "P2"})]},
                         {"text": "Предложение готово."}]
    cid, events = converse(client, ns, "alice", "Создай обращение")
    prop = next(d for t, d in events if t == "proposal")
    tickets = httpx.get(f"{DOMAIN_URL}/_test/tickets", headers=admin(ns)).json()["tickets"]
    before = len(tickets)
    assert httpx.post(f"{DOMAIN_URL}/_test/faults", json={"type": "lost_write_response_once"},
                      headers=admin(ns)).status_code == 200
    h = {**hdr("alice", ns), "Idempotency-Key": "e2e-confirm-1"}
    url = f"/v1/conversations/{cid}/proposals/{prop['proposal_id']}/confirm"
    r = client.post(url, json={"content_hash": prop["content_hash"]}, headers=h)
    assert r.status_code == 201, r.text
    assert r.json()["recovered_after_lost_response"] is True
    after = httpx.get(f"{DOMAIN_URL}/_test/tickets", headers=admin(ns)).json()["tickets"]
    assert len(after) == before + 1
    again = client.post(url, json={"content_hash": prop["content_hash"]}, headers=h)
    assert again.status_code == 200 and again.json()["ticket"]["ticket_id"] == r.json()["ticket"]["ticket_id"]
    assert len(httpx.get(f"{DOMAIN_URL}/_test/tickets", headers=admin(ns)).json()["tickets"]) == before + 1


def test_one_off_503_from_real_service_is_retried(client, llm_server, ns):
    httpx.post(f"{DOMAIN_URL}/_test/faults", json={"type": "http_503_once"}, headers=admin(ns))
    llm_server.script = [{"calls": [("get_account", {})]}, {"text": "Тариф Team."}]
    cid, events = converse(client, ns, "alice", "Какой тариф?")
    assert events[-1][1]["state"] == "completed"
    tool = [m for m in llm_server.requests[1]["body"]["messages"] if m["role"] == "tool"][0]
    assert json.loads(tool["content"])["plan"] == "Team"


def test_provider_429_is_retried_over_real_http(client, llm_server, ns):
    llm_server.script = [{"status": 429, "headers": {"Retry-After": "0"}}, {"text": "Ответ после повтора."}]
    cid, events = converse(client, ns, "alice", "Привет")
    done = events[-1][1]
    assert done["state"] == "completed" and len(llm_server.requests) == 2
    rid = done["request_id"]
    view = client.get(f"/v1/requests/{rid}", headers=hdr("alice", ns)).json()
    assert view["metrics"]["llm_retries"] == 1 and view["metrics"]["llm"][0]["attempts"] == 2
