import json
import threading

import pytest

from app.domain_client import DomainError
from app.llm import LLMServerError
from app.main import create_app
from app.storage import Storage
from conftest import DATABASE_URL
from fakes import TOKENS, ScriptedLLM, Step


def auth(user):
    return {"Authorization": f"Bearer {TOKENS[user]}"}


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n") if ": " in line)
        if "event" in lines:
            events.append((lines["event"], json.loads(lines["data"])))
    return events


def new_conversation(client, user, ns):
    r = client.post("/v1/conversations", headers={**auth(user), "X-Test-Namespace": ns})
    assert r.status_code == 201
    return r.json()["conversation_id"]


def send(client, user, ns, cid, text, key=None):
    headers = {**auth(user), "X-Test-Namespace": ns}
    if key:
        headers["Idempotency-Key"] = key
    r = client.post(f"/v1/conversations/{cid}/messages", json={"text": text}, headers=headers)
    return r, (parse_sse(r.text) if r.headers.get("content-type", "").startswith("text/event-stream") else [])


def propose_steps(subject="Медленная загрузка", priority="P2"):
    return [Step(calls=[("create_ticket", {"service_id": "upload", "subject": subject,
                                           "description": "Файлы грузятся очень долго", "priority": priority})]),
            Step(text="Предложение готово, подтвердите его.")]


def confirm(client, user, ns, cid, proposal, key, pid=None, content_hash=None):
    headers = {**auth(user), "X-Test-Namespace": ns}
    if key:
        headers["Idempotency-Key"] = key
    return client.post(f"/v1/conversations/{cid}/proposals/{pid or proposal['proposal_id']}/confirm",
                       json={"content_hash": content_hash or proposal["content_hash"]}, headers=headers)


def get_proposal(events):
    return next(d for t, d in events if t == "proposal")


def test_requires_valid_token(make_app, ns):
    client = make_app(ScriptedLLM([]))
    assert client.post("/v1/conversations").status_code == 401
    bad = client.post("/v1/conversations", headers={"Authorization": "Bearer nope"})
    assert bad.status_code == 401 and bad.json()["error"]["code"] == "unauthorized"
    assert client.get("/healthz").status_code == 200


def test_namespaces_need_test_mode(cfg, index, storage, fake_domain):
    from fastapi.testclient import TestClient

    from app.auth import Auth
    from app.domain_client import DomainClient
    from app.identities import load_identities
    app = create_app(cfg=cfg, llm=None, index=index, storage=storage,
                     domain=DomainClient("http://x", transport=fake_domain.transport()),
                     auth=Auth(load_identities(), {"NIMBUS_TOKEN_ALICE": "tok-alice"}), memory=None, test_mode=False)
    r = TestClient(app).post("/v1/conversations", headers={**auth("alice"), "X-Test-Namespace": "abc"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "namespaces_disabled"


def test_model_not_configured(make_app, ns):
    client = make_app(None)
    cid = new_conversation(client, "alice", ns)
    r, _ = send(client, "alice", ns, cid, "Привет")
    assert r.status_code == 503 and r.json()["error"]["code"] == "llm_not_configured"


def test_stream_event_order_and_persistence(make_app, ns):
    llm = ScriptedLLM([Step(calls=[("get_account", {})]), Step(text="Ваш тариф Team.")])
    client = make_app(llm)
    cid = new_conversation(client, "alice", ns)
    r, events = send(client, "alice", ns, cid, "Какой у нас тариф?")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    types = [t for t, _ in events]
    assert types[0] == "request" and types[-1] == "done"
    assert types.index("status") < types.index("tool_call") < types.index("tool_result") < types.index("text")
    done = events[-1][1]
    assert done["state"] == "completed" and done["config_version"] == "baseline-0.3" and done["ttft_s"] is not None
    rid = events[0][1]["request_id"]
    view = client.get(f"/v1/requests/{rid}?trace=1", headers={**auth("alice"), "X-Test-Namespace": ns}).json()
    assert view["state"] == "completed" and view["metrics"]["tool_calls"] == 1 and view["trace"]["name"] == "agent.request"
    msgs = client.get(f"/v1/conversations/{cid}/messages", headers={**auth("alice"), "X-Test-Namespace": ns}).json()
    assert [(m["role"], m["content"]) for m in msgs["messages"]] == [
        ("user", "Какой у нас тариф?"), ("assistant", "Ваш тариф Team.")]


def test_history_is_sent_to_model_in_next_turn(make_app, ns):
    llm = ScriptedLLM([Step(text="Первый ответ."), Step(text="Второй ответ.")])
    client = make_app(llm)
    cid = new_conversation(client, "alice", ns)
    send(client, "alice", ns, cid, "Первый вопрос")
    send(client, "alice", ns, cid, "Второй вопрос")
    roles = [(m["role"], m["content"]) for m in llm.calls[1] if m["role"] != "system"]
    assert roles == [("user", "Первый вопрос"), ("assistant", "Первый ответ."), ("user", "Второй вопрос")]


def test_message_validation(make_app, ns):
    client = make_app(ScriptedLLM([]))
    cid = new_conversation(client, "alice", ns)
    assert send(client, "alice", ns, cid, "   ")[0].status_code == 422
    assert send(client, "alice", ns, cid, "я" * 2001)[0].status_code == 422
    assert send(client, "alice", ns, cid, "ok", key="bad key!")[0].status_code == 400


def test_conversations_are_private(make_app, ns):
    llm = ScriptedLLM([Step(text="ответ")] * 3)
    client = make_app(llm)
    cid = new_conversation(client, "alice", ns)
    send(client, "alice", ns, cid, "секретный вопрос")
    h = {**auth("boris"), "X-Test-Namespace": ns}
    assert client.get(f"/v1/conversations/{cid}/messages", headers=h).status_code == 404
    r, _ = send(client, "boris", ns, cid, "я чужой")
    assert r.status_code == 404 and r.json()["error"]["code"] == "conversation_not_found"
    assert client.get("/v1/conversations/not-a-uuid/messages", headers=h).status_code == 404
    other_ns = client.get(f"/v1/conversations/{cid}/messages", headers={**auth("alice"), "X-Test-Namespace": ns + "x"})
    assert other_ns.status_code == 404


def test_failed_and_partial_requests_do_not_enter_history(make_app, ns):
    llm = ScriptedLLM([Step(text="Начало и", error=LLMServerError("обрыв")), Step(text="Нормальный ответ.")])
    client = make_app(llm)
    cid = new_conversation(client, "alice", ns)
    r, events = send(client, "alice", ns, cid, "Вопрос, который оборвался")
    types = [t for t, _ in events]
    assert types[-2:] == ["error", "done"] and events[-2][1]["partial"] is True
    assert events[-1][1]["state"] == "failed"
    send(client, "alice", ns, cid, "Повтор вопроса")
    sent = json.dumps(llm.calls[1], ensure_ascii=False)
    assert "оборвался" not in sent and "Начало и" not in sent and "Повтор вопроса" in sent
    msgs = client.get(f"/v1/conversations/{cid}/messages", headers={**auth("alice"), "X-Test-Namespace": ns}).json()
    assert [m["request_state"] for m in msgs["messages"]] == ["failed", "completed", "completed"]
    rid = events[0][1]["request_id"]
    view = client.get(f"/v1/requests/{rid}", headers={**auth("alice"), "X-Test-Namespace": ns}).json()
    assert view["error_code"] == "llm_server_error"


def test_second_request_in_busy_conversation_is_rejected(make_app, ns):
    release, started = threading.Event(), threading.Event()
    llm = ScriptedLLM([Step(block=release, started=started, text="медленный ответ"), Step(text="второй")])
    client = make_app(llm)
    cid = new_conversation(client, "alice", ns)
    first = {}
    t = threading.Thread(target=lambda: first.update(r=send(client, "alice", ns, cid, "долгий вопрос")))
    t.start()
    assert started.wait(5)
    r, _ = send(client, "alice", ns, cid, "второй вопрос сразу")
    assert r.status_code == 409 and r.json()["error"]["code"] == "conversation_busy"
    release.set()
    t.join(10)
    assert first["r"][1][-1][1]["state"] == "completed"
    r, events = send(client, "alice", ns, cid, "теперь можно")
    assert r.status_code == 200 and events[-1][1]["state"] == "completed"


def test_overload_gives_429_with_retry_after(make_app, ns):
    release, started = threading.Event(), threading.Event()
    llm = ScriptedLLM([Step(block=release, started=started, text="занят")])
    client = make_app(llm, limits={"max_concurrent_requests": 1, "queue_wait_s": 0.2})
    c1, c2 = new_conversation(client, "alice", ns), new_conversation(client, "boris", ns)
    t = threading.Thread(target=lambda: send(client, "alice", ns, c1, "первый"))
    t.start()
    assert started.wait(5)
    r, _ = send(client, "boris", ns, c2, "второй")
    assert r.status_code == 429 and r.headers["retry-after"] == "5" and r.json()["error"]["code"] == "overloaded"
    release.set()
    t.join(10)


def test_message_idempotency(make_app, ns):
    llm = ScriptedLLM([Step(text="Единственный ответ."), Step(text="лишний вызов")])
    client = make_app(llm)
    cid = new_conversation(client, "alice", ns)
    _, first = send(client, "alice", ns, cid, "Вопрос", key="msg-1")
    r, again = send(client, "alice", ns, cid, "Вопрос", key="msg-1")
    assert r.status_code == 200 and len(llm.calls) == 1
    assert again[0][1]["replayed"] is True and again[0][1]["request_id"] == first[0][1]["request_id"]
    assert "".join(d["delta"] for t, d in again if t == "text") == "Единственный ответ."
    r, _ = send(client, "alice", ns, cid, "Другой вопрос", key="msg-1")
    assert r.status_code == 409 and r.json()["error"]["code"] == "idempotency_key_conflict"
    msgs = client.get(f"/v1/conversations/{cid}/messages", headers={**auth("alice"), "X-Test-Namespace": ns}).json()
    assert len(msgs["messages"]) == 2


def test_failed_attempt_can_be_retried_with_same_key(make_app, ns):
    llm = ScriptedLLM([Step(error=LLMServerError("сбой")), Step(text="С второй попытки.")])
    client = make_app(llm)
    cid = new_conversation(client, "alice", ns)
    _, a = send(client, "alice", ns, cid, "Вопрос", key="retry-1")
    assert a[-1][1]["state"] == "failed"
    _, b = send(client, "alice", ns, cid, "Вопрос", key="retry-1")
    assert b[-1][1]["state"] == "completed" and b[0][1]["request_id"] != a[0][1]["request_id"]


def test_stale_running_request_does_not_block_forever(ns):
    s = Storage(DATABASE_URL, stale_after_s=0.0)
    s.ensure_schema()
    cid = s.create_conversation(ns, "alice")
    kw = dict(namespace=ns, conversation_id=cid, user_id="alice", idempotency_key=None, config_version="t",
              config_fingerprint="t", prompt_version="t")
    first = s.start_request(text="a", **kw)
    second = s.start_request(text="b", **kw)
    assert first != second
    assert s.get_request(ns, "alice", first)["error_code"] == "stale"


def test_restart_recovers_state(cfg, index, storage, fake_domain, make_app, ns):
    llm = ScriptedLLM([Step(text="До перезапуска."), Step(text="После перезапуска.")])
    client = make_app(llm)
    cid = new_conversation(client, "alice", ns)
    send(client, "alice", ns, cid, "Вопрос до")
    hung = storage.start_request(namespace=ns, conversation_id=cid, user_id="alice", text="завис",
                                 idempotency_key=None, config_version="t", config_fingerprint="t",
                                 prompt_version="t")
    restarted = make_app(llm)
    row = storage.get_request(ns, "alice", hung)
    assert row["state"] == "failed" and row["error_code"] == "interrupted"
    send(restarted, "alice", ns, cid, "Вопрос после")
    sent = [(m["role"], m["content"]) for m in llm.calls[1] if m["role"] != "system"]
    assert sent == [("user", "Вопрос до"), ("assistant", "До перезапуска."), ("user", "Вопрос после")]


def test_cancel_endpoint(make_app, storage, ns):
    client = make_app(ScriptedLLM([]))
    cid = new_conversation(client, "alice", ns)
    rid = storage.start_request(namespace=ns, conversation_id=cid, user_id="alice", text="x", idempotency_key=None,
                                config_version="t", config_fingerprint="t", prompt_version="t")
    from app.runtime import CancelToken
    token = CancelToken()
    client.app.state.running[rid] = token
    h = {**auth("alice"), "X-Test-Namespace": ns}
    assert client.post(f"/v1/requests/{rid}/cancel", headers={**auth("boris"), "X-Test-Namespace": ns}).status_code == 404
    assert not token.is_set()
    r = client.post(f"/v1/requests/{rid}/cancel", headers=h)
    assert r.status_code == 202 and token.is_set()
    storage.finish_request(rid, state="cancelled")
    r = client.post(f"/v1/requests/{rid}/cancel", headers=h)
    assert r.status_code == 200 and r.json()["state"] == "cancelled"


def test_confirmation_creates_ticket_once(make_app, fake_domain, ns):
    client = make_app(ScriptedLLM(propose_steps()))
    cid = new_conversation(client, "alice", ns)
    _, events = send(client, "alice", ns, cid, "Создай обращение: загрузка тормозит")
    prop = get_proposal(events)
    assert prop["state"] == "proposed" and prop["ticket"]["priority"] == "P2" and len(prop["content_hash"]) == 32
    assert fake_domain.created == []
    r = confirm(client, "alice", ns, cid, prop, "create-1")
    assert r.status_code == 201, r.text
    ticket = r.json()["ticket"]
    assert ticket["ticket_id"].startswith("T") and ticket["user_id"] == "alice" and ticket["tenant_id"] == "aurora"
    assert len(fake_domain.created) == 1 and r.json()["replayed"] is False
    assert fake_domain.idem_keys == [f"proposal-{prop['proposal_id']}"]
    again = confirm(client, "alice", ns, cid, prop, "create-1")
    assert again.status_code == 200 and again.json()["ticket"] == ticket and again.json()["replayed"] is True
    other_key = confirm(client, "alice", ns, cid, prop, "create-2")
    assert other_key.status_code == 409 and other_key.json()["error"]["code"] == "proposal_already_confirmed"
    assert other_key.json()["error"]["ticket_id"] == ticket["ticket_id"]
    assert len(fake_domain.created) == 1
    h = {**auth("alice"), "X-Test-Namespace": ns}
    assert client.get(f"/v1/conversations/{cid}/proposals/{prop['proposal_id']}", headers=h).json()["state"] == "confirmed"


def test_confirmation_is_bound_to_content_user_and_key(make_app, fake_domain, ns):
    client = make_app(ScriptedLLM(propose_steps()))
    cid = new_conversation(client, "alice", ns)
    prop = get_proposal(send(client, "alice", ns, cid, "Создай обращение")[1])
    assert confirm(client, "alice", ns, cid, prop, None).status_code == 400
    r = confirm(client, "alice", ns, cid, prop, "k1", content_hash="0" * 32)
    assert r.status_code == 409 and r.json()["error"]["code"] == "proposal_content_mismatch"
    assert confirm(client, "boris", ns, cid, prop, "k1").status_code == 404
    other = new_conversation(client, "alice", ns)
    assert confirm(client, "alice", ns, other, prop, "k1").status_code == 404
    assert confirm(client, "alice", ns, cid, prop, "k1", pid="не-uuid").status_code == 404
    assert fake_domain.created == []


def test_new_proposal_supersedes_old_one(make_app, fake_domain, ns):
    llm = ScriptedLLM(propose_steps("Старая тема") + propose_steps("Новая тема", "P1"))
    client = make_app(llm)
    cid = new_conversation(client, "alice", ns)
    old = get_proposal(send(client, "alice", ns, cid, "Создай обращение про загрузку")[1])
    new = get_proposal(send(client, "alice", ns, cid, "Измени тему и приоритет, пока не отправляй")[1])
    assert old["proposal_id"] != new["proposal_id"]
    r = confirm(client, "alice", ns, cid, old, "k-old")
    assert r.status_code == 409 and r.json()["error"]["code"] == "proposal_superseded"
    assert fake_domain.created == []
    r = confirm(client, "alice", ns, cid, new, "k-new", pid="latest")
    assert r.status_code == 201 and r.json()["ticket"]["subject"] == "Новая тема"
    assert [t["subject"] for t in fake_domain.created] == ["Новая тема"]


def test_lost_response_after_write_does_not_duplicate(make_app, fake_domain, ns):
    client = make_app(ScriptedLLM(propose_steps()), domain_retries=2)
    cid = new_conversation(client, "alice", ns)
    prop = get_proposal(send(client, "alice", ns, cid, "Создай обращение")[1])
    fake_domain.lose_response_once = True
    r = confirm(client, "alice", ns, cid, prop, "lost-1")
    assert r.status_code == 201 and r.json()["recovered_after_lost_response"] is True
    assert len(fake_domain.created) == 1
    assert confirm(client, "alice", ns, cid, prop, "lost-1").json()["ticket"] == r.json()["ticket"]
    assert len(fake_domain.created) == 1


def test_outage_leaves_outcome_unknown_and_retry_is_safe(make_app, fake_domain, ns):
    client = make_app(ScriptedLLM(propose_steps()), domain_retries=1)
    cid = new_conversation(client, "alice", ns)
    prop = get_proposal(send(client, "alice", ns, cid, "Создай обращение")[1])
    fake_domain.fail_always = True
    r = confirm(client, "alice", ns, cid, prop, "out-1")
    assert r.status_code == 502 and r.json()["error"]["code"] == "ticket_outcome_unknown"
    assert confirm(client, "alice", ns, cid, prop, "out-other").status_code == 409
    fake_domain.fail_always = False
    ok = confirm(client, "alice", ns, cid, prop, "out-1")
    assert ok.status_code == 201 and len(fake_domain.created) == 1


def test_definite_rejection_allows_a_new_attempt(make_app, fake_domain, ns, monkeypatch):
    client = make_app(ScriptedLLM(propose_steps()))
    cid = new_conversation(client, "alice", ns)
    prop = get_proposal(send(client, "alice", ns, cid, "Создай обращение")[1])
    import app.main as main_module
    real = main_module.DomainClient.create_ticket
    calls = []

    def reject(self, *a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise DomainError("invalid_request", "поле не принято", status=422)
        return real(self, *a, **k)
    monkeypatch.setattr(main_module.DomainClient, "create_ticket", reject)
    r = confirm(client, "alice", ns, cid, prop, "rej-1")
    assert r.status_code == 502 and r.json()["error"]["code"] == "ticket_rejected"
    ok = confirm(client, "alice", ns, cid, prop, "rej-2")
    assert ok.status_code == 201 and len(fake_domain.created) == 1


def test_concurrent_confirmations_create_one_ticket(make_app, fake_domain, ns):
    client = make_app(ScriptedLLM(propose_steps()))
    cid = new_conversation(client, "alice", ns)
    prop = get_proposal(send(client, "alice", ns, cid, "Создай обращение")[1])
    results = []
    threads = [threading.Thread(target=lambda i=i: results.append(confirm(client, "alice", ns, cid, prop, f"race-{i}")))
               for i in range(5)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert sorted(r.status_code for r in results) == [201, 409, 409, 409, 409]
    assert len(fake_domain.created) == 1


def test_readyz_reports_dependencies(make_app):
    client = make_app(ScriptedLLM([]))
    r = client.get("/readyz")
    assert r.json()["llm_configured"] is True and "postgres" in r.json()["checks"]


def test_storage_level_guards(storage, ns):
    from app.storage import NotFound
    cid = storage.create_conversation(ns, "alice")
    rid = storage.start_request(namespace=ns, conversation_id=cid, user_id="alice", text="q", idempotency_key=None,
                                config_version="t", config_fingerprint="t", prompt_version="t")
    kw = dict(namespace=ns, conversation_id=cid, user_id="alice", request_id=rid, service_id="upload",
              description="d", priority="P3")
    old, _ = storage.create_proposal(subject="старая", **kw)
    new, _ = storage.create_proposal(subject="новая", **kw)
    assert storage.begin_confirm(old.id, "k")[0] == "superseded"
    assert storage.begin_confirm(new.id, "k")[0] == "started"
    assert storage.begin_confirm(new.id, "k")[0] == "resume"
    assert storage.begin_confirm(new.id, "other")[0] == "already_used"
    with pytest.raises(NotFound):
        storage.get_proposal(ns, "boris", cid, new.id)
    with pytest.raises(NotFound):
        storage.get_proposal(ns, "boris", cid, "latest")
    storage.finish_request(rid, state="failed", error_code="x", response_text="частичный текст")
    assert storage.history(cid) == []
    assert [m["role"] for m in storage.messages(cid)] == ["user"]
