import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from fakes import TOKENS, ScriptedLLM, Step


@pytest.fixture
def live(make_app):
    servers = []

    def start(llm, **kw):
        client = make_app(llm, **kw)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(client.app, host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        servers.append((server, thread))
        return client, f"http://127.0.0.1:{port}"

    yield start
    for server, thread in servers:
        server.should_exit = True
        thread.join(5)


def headers(user, ns):
    return {"Authorization": f"Bearer {TOKENS[user]}", "X-Test-Namespace": ns}


def wait_state(storage, ns, user, rid, timeout=6.0):
    end = time.time() + timeout
    while time.time() < end:
        row = storage.get_request(ns, user, rid)
        if row["state"] != "running":
            return row
        time.sleep(0.05)
    raise AssertionError("запрос остался в состоянии running")


def start_conversation(url, ns):
    r = httpx.post(f"{url}/v1/conversations", headers=headers("alice", ns))
    return r.json()["conversation_id"]


def test_text_arrives_before_the_answer_is_finished_and_disconnect_cancels(live, storage, ns):
    llm = ScriptedLLM([Step(wait_for_cancel=True, text="не должно появиться"), Step(text="после отмены")])
    client, url = live(llm)
    cid = start_conversation(url, ns)
    rid = None
    got_text = False
    started = time.monotonic()
    with httpx.Client(timeout=10) as http:
        with http.stream("POST", f"{url}/v1/conversations/{cid}/messages", json={"text": "долгий вопрос"},
                         headers=headers("alice", ns)) as r:
            event = None
            for line in r.iter_lines():
                if line.startswith("event:"):
                    event = line.split(": ", 1)[1]
                elif line.startswith("data:"):
                    data = json.loads(line[6:])
                    rid = data.get("request_id", rid)
                    if event == "text":
                        got_text = data["delta"] == "начало ответа"
                        break
    assert got_text and time.monotonic() - started < 5
    row = wait_state(storage, ns, "alice", rid)
    assert row["state"] == "cancelled" and row["stop_reason"] == "client_cancelled"
    assert row["partial_text"] == "начало ответа" and row["response_text"] is None
    msgs = storage.messages(cid)
    assert [m["role"] for m in msgs] == ["user"]
    assert client.app.state.running == {}
    r = httpx.post(f"{url}/v1/conversations/{cid}/messages", json={"text": "новый вопрос"},
                   headers=headers("alice", ns), timeout=10)
    deltas = [json.loads(line[6:])["delta"] for line in r.text.splitlines()
              if line.startswith("data:") and '"delta"' in line]
    assert r.status_code == 200 and "".join(deltas) == "после отмены"
    assert "долгий вопрос" not in json.dumps(llm.calls[1], ensure_ascii=False)


def test_explicit_cancel_ends_stream_with_cancelled_state(live, storage, ns):
    llm = ScriptedLLM([Step(wait_for_cancel=True, text="x")])
    client, url = live(llm)
    cid = start_conversation(url, ns)
    events = []
    with httpx.Client(timeout=10) as http:
        with http.stream("POST", f"{url}/v1/conversations/{cid}/messages", json={"text": "вопрос"},
                         headers=headers("alice", ns)) as r:
            event, rid = None, None
            for line in r.iter_lines():
                if line.startswith("event:"):
                    event = line.split(": ", 1)[1]
                elif line.startswith("data:"):
                    data = json.loads(line[6:])
                    events.append((event, data))
                    rid = data["request_id"]
                    if event == "text":
                        c = httpx.post(f"{url}/v1/requests/{rid}/cancel", headers=headers("alice", ns))
                        assert c.status_code == 202
        assert events[-1][0] == "done" and events[-1][1]["state"] == "cancelled"
    assert storage.get_request(ns, "alice", rid)["state"] == "cancelled"
