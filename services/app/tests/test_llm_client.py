import json
import threading
import time

import httpx
import pytest

from app.llm import (ChatClient, LLMAuthError, LLMConnectionError, LLMRateLimited, LLMServerError,
                     LLMTimeout, ThinkStripper)
from app.runtime import Cancelled, CancelToken, Deadline


def chunk(content=None, tool_calls=None, finish=None, usage=None, reasoning=None):
    delta = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    obj = {"choices": [{"delta": delta, "finish_reason": finish}] if (delta or finish) else []}
    if usage:
        obj["usage"] = usage
    return obj


def sse(chunks):
    return ("".join(f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


def ok(chunks):
    return httpx.Response(200, content=sse(chunks), headers={"content-type": "text/event-stream"})


def client_for(handler, **kw):
    return ChatClient("http://llm.test/v1/", "secret-key", "m", transport=httpx.MockTransport(handler), **kw)


def call(client, *, tools=None, cancel=None, deadline=None, retries=2):
    pieces = []
    result = client.complete([{"role": "user", "content": "привет"}], tools, max_tokens=50, temperature=0.0,
                             extra_body=None, on_text=pieces.append, cancel=cancel or CancelToken(),
                             deadline=deadline or Deadline(30), max_retries=retries)
    return result, pieces


def test_streams_text_and_usage():
    def handler(req):
        body = json.loads(req.content)
        assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
        assert req.headers["authorization"] == "Bearer secret-key"
        assert str(req.url) == "http://llm.test/v1/chat/completions"
        return ok([chunk("При"), chunk("вет"), chunk(finish="stop"),
                   chunk(usage={"prompt_tokens": 11, "completion_tokens": 3})])
    result, pieces = call(client_for(handler))
    assert pieces == ["При", "вет"] and result.text == "Привет"
    assert (result.usage.prompt_tokens, result.usage.completion_tokens, result.usage.estimated) == (11, 3, False)
    assert result.ttft_s is not None and result.finish_reason == "stop" and result.attempts == 1


def test_usage_is_estimated_when_provider_omits_it():
    result, _ = call(client_for(lambda r: ok([chunk("ответ"), chunk(finish="stop")])))
    assert result.usage.estimated and result.usage.prompt_tokens > 0 and result.usage.completion_tokens > 0


def test_tool_call_deltas_are_assembled():
    tcs = [
        [{"index": 0, "id": "c1", "function": {"name": "get_ticket", "arguments": ""}}],
        [{"index": 0, "function": {"arguments": '{"ticket_'}}],
        [{"index": 0, "function": {"arguments": 'id": "T100"}'}}],
        [{"index": 1, "id": "c2", "function": {"name": "get_account", "arguments": "{}"}}],
    ]
    result, pieces = call(client_for(lambda r: ok([chunk(tool_calls=t) for t in tcs] + [chunk(finish="tool_calls")])))
    assert pieces == []
    assert [(c.id, c.name, c.arguments) for c in result.tool_calls] == [
        ("c1", "get_ticket", '{"ticket_id": "T100"}'), ("c2", "get_account", "{}")]


def test_think_blocks_and_reasoning_are_not_shown():
    chunks = [chunk(reasoning="размышляю"), chunk("<thi"), chunk("nk>скрыто</th"), chunk("ink>\n\nОтвет"),
              chunk(" готов")]
    result, pieces = call(client_for(lambda r: ok(chunks)))
    assert result.text == "Ответ готов" and "".join(pieces) == "Ответ готов"
    assert result.reasoning_chars == len("размышляю")


def test_think_stripper_edge_cases():
    s = ThinkStripper()
    out = s.feed("a<think>b</think>c<think>unfinished")
    assert out == "ac" and s.flush() == ""
    s = ThinkStripper()
    assert s.feed("x <") + s.feed("b>") + s.flush() == "x <b>"


def test_retries_429_with_retry_after_then_succeeds():
    seen = []

    def handler(req):
        seen.append(1)
        if len(seen) == 1:
            return httpx.Response(429, json={"error": "slow down"}, headers={"Retry-After": "0"})
        return ok([chunk("ок"), chunk(finish="stop")])
    result, pieces = call(client_for(handler))
    assert result.text == "ок" and result.attempts == 2
    assert result.retries[0]["error"] == "llm_rate_limited" and result.retries[0]["status"] == 429


def test_persistent_5xx_gives_up_after_retries():
    count = []

    def handler(req):
        count.append(1)
        return httpx.Response(503, text="down", headers={"Retry-After": "0"})
    with pytest.raises(LLMServerError) as e:
        call(client_for(handler), retries=2)
    assert len(count) == 3 and e.value.attempts == 3 and len(e.value.retries) == 2


def test_auth_error_is_not_retried():
    count = []

    def handler(req):
        count.append(1)
        return httpx.Response(401, json={"error": "bad key"})
    with pytest.raises(LLMAuthError):
        call(client_for(handler))
    assert len(count) == 1


def test_timeout_is_retried_and_mapped():
    n = []

    def handler(req):
        n.append(1)
        if len(n) == 1:
            raise httpx.ReadTimeout("slow")
        return ok([chunk("ок")])
    result, _ = call(client_for(handler))
    assert result.attempts == 2 and result.retries[0]["error"] == "llm_timeout"

    def always(req):
        raise httpx.ConnectTimeout("no route")
    with pytest.raises(LLMTimeout):
        call(client_for(always), retries=1)


def test_no_retry_after_text_was_delivered():
    n = []

    def handler(req):
        n.append(1)

        def body():
            yield f"data: {json.dumps(chunk('начало'))}\n\n".encode()
            raise httpx.ReadError("connection reset")
        return httpx.Response(200, content=body(), headers={"content-type": "text/event-stream"})
    pieces = []
    with pytest.raises(LLMConnectionError):
        client_for(handler).complete([{"role": "user", "content": "x"}], None, max_tokens=10, temperature=0,
                                     extra_body=None, on_text=pieces.append, cancel=CancelToken(),
                                     deadline=Deadline(30), max_retries=3)
    assert pieces == ["начало"] and len(n) == 1


def test_error_chunk_inside_stream():
    with pytest.raises(LLMServerError):
        call(client_for(lambda r: ok([{"error": {"message": "overloaded"}}])), retries=0)


def test_json_fallback_when_provider_does_not_stream():
    data = {"choices": [{"message": {"content": "<think>x</think>Готово", "tool_calls": [
        {"id": "a", "function": {"name": "get_account", "arguments": "{}"}}]}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
    result, pieces = call(client_for(lambda r: httpx.Response(200, json=data)))
    assert result.text == "Готово" and pieces == ["Готово"]
    assert result.tool_calls[0].name == "get_account" and result.usage.prompt_tokens == 5


def test_retry_wait_longer_than_deadline_is_not_attempted():
    count = []

    def handler(req):
        count.append(1)
        return httpx.Response(429, headers={"Retry-After": "30"})
    with pytest.raises(LLMRateLimited):
        call(client_for(handler), deadline=Deadline(2))
    assert len(count) == 1


def test_cancel_closes_stream():
    gate = threading.Event()

    def handler(req):
        def body():
            yield f"data: {json.dumps(chunk('a'))}\n\n".encode()
            gate.wait(5)
            yield f"data: {json.dumps(chunk('b'))}\n\n".encode()
        return httpx.Response(200, content=body(), headers={"content-type": "text/event-stream"})
    cancel = CancelToken()
    started = time.monotonic()
    threading.Timer(0.2, lambda: (cancel.set(), gate.set())).start()
    with pytest.raises(Cancelled):
        call(client_for(handler), cancel=cancel)
    assert time.monotonic() - started < 3


def test_429_without_retry_after_gets_more_retries_and_longer_backoff(monkeypatch):
    waits = []
    monkeypatch.setattr(CancelToken, "wait", lambda self, t: waits.append(round(t)) or False)
    seen = []

    def handler(req):
        seen.append(1)
        if len(seen) <= 4:
            return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded"}})
        return ok([chunk("ок"), chunk(finish="stop")])
    result, _ = call(client_for(handler, rate_limit_retries=4, rate_limit_backoff_s=5,
                                rate_limit_backoff_max_s=30), retries=2, deadline=Deadline(300))
    assert result.text == "ок" and result.attempts == 5
    assert waits == [5, 10, 20, 30]


def test_5xx_keeps_short_backoff_and_own_retry_count(monkeypatch):
    waits = []
    monkeypatch.setattr(CancelToken, "wait", lambda self, t: waits.append(round(t, 1)) or False)
    count = []

    def handler(req):
        count.append(1)
        return httpx.Response(503)
    with pytest.raises(LLMServerError):
        call(client_for(handler, rate_limit_retries=4), retries=2, deadline=Deadline(300))
    assert len(count) == 3 and max(waits) < 2


def test_rate_limiter_spaces_requests_within_window():
    from app.llm import RateLimiter
    lim = RateLimiter(2, window_s=0.3)
    cancel, deadline = CancelToken(), Deadline(5)
    t0 = time.monotonic()
    assert lim.acquire(cancel, deadline) == 0 and lim.acquire(cancel, deadline) == 0
    waited = lim.acquire(cancel, deadline)
    assert waited > 0.2 and time.monotonic() - t0 >= 0.29


def test_rate_limiter_respects_deadline_and_cancel():
    from app.llm import RateLimiter
    lim = RateLimiter(1, window_s=10)
    lim.acquire(CancelToken(), Deadline(5))
    with pytest.raises(LLMRateLimited):
        lim.acquire(CancelToken(), Deadline(1))
    cancel = CancelToken()
    threading.Timer(0.1, cancel.set).start()
    with pytest.raises(Cancelled):
        lim.acquire(cancel, Deadline(30))


def test_client_waits_for_local_limit_and_reports_queue_time():
    calls = []

    def handler(req):
        calls.append(time.monotonic())
        return ok([chunk("ок"), chunk(finish="stop")])
    client = client_for(handler, requests_per_minute=1)
    client.limiter.window_s = 0.3
    first, _ = call(client)
    second, _ = call(client)
    assert first.queued_s == 0 and second.queued_s > 0.1
    assert calls[1] - calls[0] >= 0.25


def test_retry_after_zero_still_waits_one_second(monkeypatch):
    waits = []
    monkeypatch.setattr(CancelToken, "wait", lambda self, t: waits.append(round(t)) or False)
    seen = []

    def handler(req):
        seen.append(1)
        if len(seen) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return ok([chunk("ок"), chunk(finish="stop")])
    result, _ = call(client_for(handler))
    assert result.text == "ок" and waits == [1]
