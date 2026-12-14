from __future__ import annotations

import json
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import httpx

from .runtime import Cancelled, CancelToken, Deadline, DeadlineExceeded


class LLMError(Exception):
    code = "llm_error"
    retryable = False

    def __init__(self, message: str, *, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after
        self.attempts = 1
        self.retries: list[dict] = []


class LLMRateLimited(LLMError):
    code = "llm_rate_limited"
    retryable = True


class LLMServerError(LLMError):
    code = "llm_server_error"
    retryable = True


class LLMTimeout(LLMError):
    code = "llm_timeout"
    retryable = True


class LLMConnectionError(LLMError):
    code = "llm_unavailable"
    retryable = True


class LLMBadRequest(LLMError):
    code = "llm_bad_request"


class LLMAuthError(LLMError):
    code = "llm_auth"


@dataclass
class ToolCallReq:
    id: str
    name: str
    arguments: str


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated: bool = False


@dataclass
class LLMResult:
    text: str
    tool_calls: list[ToolCallReq]
    finish_reason: str | None
    usage: Usage
    ttft_s: float | None
    duration_s: float
    attempts: int = 1
    retries: list[dict] = field(default_factory=list)
    reasoning_chars: int = 0
    queued_s: float = 0.0


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 2) // 3)


def estimate_message_tokens(messages: list[dict]) -> int:
    return sum(estimate_tokens(json.dumps(m, ensure_ascii=False)) for m in messages)


class ThinkStripper:
    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self):
        self.inside = False
        self.buf = ""
        self._started = False

    def _partial(self, tag: str) -> int:
        for k in range(min(len(tag) - 1, len(self.buf)), 0, -1):
            if self.buf.endswith(tag[:k]):
                return k
        return 0

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        out: list[str] = []
        while True:
            tag = self.CLOSE if self.inside else self.OPEN
            i = self.buf.find(tag)
            if i >= 0:
                if not self.inside:
                    out.append(self.buf[:i])
                self.buf = self.buf[i + len(tag):]
                self.inside = not self.inside
                continue
            keep = self._partial(tag)
            head = self.buf[:len(self.buf) - keep]
            if not self.inside:
                out.append(head)
            self.buf = self.buf[len(self.buf) - keep:]
            break
        text = "".join(out)
        if not self._started:
            text = text.lstrip()
            if text:
                self._started = True
        return text

    def flush(self) -> str:
        rest = "" if self.inside else self.buf
        self.buf = ""
        if not self._started:
            rest = rest.lstrip()
        return rest


def _retry_after(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("retry-after")
    try:
        return max(0.0, float(raw)) if raw is not None else None
    except ValueError:
        return None


def _status_error(resp: httpx.Response) -> LLMError:
    status = resp.status_code
    snippet = resp.text[:200].replace("\n", " ")
    if status == 429:
        return LLMRateLimited(f"429: {snippet}", status=status, retry_after=_retry_after(resp))
    if status in (401, 403):
        return LLMAuthError(f"{status}: ключ не принят провайдером", status=status)
    if status == 408:
        return LLMTimeout(f"408: {snippet}", status=status)
    if status >= 500:
        return LLMServerError(f"{status}: {snippet}", status=status, retry_after=_retry_after(resp))
    return LLMBadRequest(f"{status}: {snippet}", status=status)


class RateLimiter:
    def __init__(self, per_minute: int, window_s: float = 60.0):
        self.per_minute = per_minute
        self.window_s = window_s
        self._sent: deque = deque()
        self._lock = threading.Lock()

    def acquire(self, cancel: CancelToken, deadline: Deadline) -> float:
        if self.per_minute <= 0:
            return 0.0
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                while self._sent and now - self._sent[0] >= self.window_s:
                    self._sent.popleft()
                if len(self._sent) < self.per_minute:
                    self._sent.append(now)
                    return round(waited, 3)
                wait = self.window_s - (now - self._sent[0]) + 0.01
            if wait >= deadline.remaining():
                raise LLMRateLimited("локальный лимит запросов к модели: не хватает времени до дедлайна")
            if cancel.wait(wait):
                raise Cancelled()
            waited += wait


class ChatClient:
    def __init__(self, base_url: str, api_key: str, model: str, *, connect_timeout: float = 5.0,
                 read_timeout: float = 60.0, strip_think: bool = True, transport=None,
                 requests_per_minute: int = 0, backoff_base_s: float = 0.5, backoff_max_s: float = 4.0,
                 rate_limit_retries: int = 2, rate_limit_backoff_s: float = 5.0,
                 rate_limit_backoff_max_s: float = 30.0):
        self.limiter = RateLimiter(requests_per_minute)
        self.backoff_base_s, self.backoff_max_s = backoff_base_s, backoff_max_s
        self.rate_limit_retries = rate_limit_retries
        self.rate_limit_backoff_s, self.rate_limit_backoff_max_s = rate_limit_backoff_s, rate_limit_backoff_max_s
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.strip_think = strip_think
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=connect_timeout, read=read_timeout, write=10.0, pool=5.0),
            transport=transport)

    @property
    def url(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"

    def complete(self, messages: list[dict], tools: list[dict] | None, *, max_tokens: int,
                 temperature: float, extra_body: dict | None, on_text, cancel: CancelToken,
                 deadline: Deadline, max_retries: int = 2) -> LLMResult:
        retries: list[dict] = []
        emitted = [False]
        queued = 0.0

        def deliver(piece: str) -> None:
            emitted[0] = True
            on_text(piece)

        attempt = 0
        while True:
            attempt += 1
            try:
                queued += self.limiter.acquire(cancel, deadline)
                result = self._once(messages, tools, max_tokens, temperature, extra_body, deliver,
                                    cancel, deadline)
                result.attempts = attempt
                result.retries = retries
                result.queued_s = round(queued, 3)
                return result
            except LLMError as e:
                e.attempts = attempt
                e.retries = retries
                if cancel.is_set():
                    raise Cancelled()
                limited = isinstance(e, LLMRateLimited)
                allowed = max(max_retries, self.rate_limit_retries) if limited else max_retries
                if not e.retryable or emitted[0] or attempt > allowed:
                    raise
                if limited:
                    base, cap = self.rate_limit_backoff_s, self.rate_limit_backoff_max_s
                else:
                    base, cap = self.backoff_base_s, self.backoff_max_s
                wait = max(e.retry_after, 1.0) if e.retry_after is not None else base * 2 ** (attempt - 1)
                wait = min(wait, cap) + random.uniform(0, 0.1)
                if wait >= deadline.remaining():
                    raise
                retries.append({"attempt": attempt, "error": e.code, "status": e.status,
                                "wait_s": round(wait, 2)})
                if cancel.wait(wait):
                    raise Cancelled()

    def _once(self, messages, tools, max_tokens, temperature, extra_body, on_text, cancel, deadline):
        body = {"model": self.model, "messages": messages, "stream": True,
                "stream_options": {"include_usage": True}, "max_tokens": max_tokens,
                "temperature": temperature}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        body.update(extra_body or {})
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        started = time.monotonic()
        try:
            with self._client.stream("POST", self.url, json=body, headers=headers) as resp:
                unregister = cancel.on_cancel(resp.close)
                try:
                    if resp.status_code != 200:
                        resp.read()
                        raise _status_error(resp)
                    ctype = resp.headers.get("content-type", "")
                    if "text/event-stream" not in ctype:
                        resp.read()
                        return self._from_json(resp.json(), on_text, started)
                    return self._read_stream(resp, on_text, cancel, deadline, started, messages)
                finally:
                    unregister()
        except httpx.TimeoutException as e:
            if cancel.is_set():
                raise Cancelled()
            raise LLMTimeout(f"таймаут: {type(e).__name__}") from e
        except httpx.TransportError as e:
            if cancel.is_set():
                raise Cancelled()
            raise LLMConnectionError(f"соединение с моделью прервано: {type(e).__name__}") from e

    def _read_stream(self, resp, on_text, cancel, deadline, started, messages) -> LLMResult:
        stripper = ThinkStripper() if self.strip_think else None
        text_parts: list[str] = []
        calls: dict[int, dict] = {}
        finish = None
        usage = None
        reasoning_chars = 0
        ttft = None

        def push(piece: str) -> None:
            nonlocal ttft
            if not piece:
                return
            if ttft is None:
                ttft = time.monotonic() - started
            text_parts.append(piece)
            on_text(piece)

        for line in resp.iter_lines():
            if cancel.is_set():
                raise Cancelled()
            if deadline.expired():
                raise DeadlineExceeded()
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("error"):
                err = obj["error"]
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise LLMServerError(f"ошибка в потоке: {str(msg)[:200]}")
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices") or []:
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if content:
                    push(stripper.feed(content) if stripper else content)
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if reasoning:
                    reasoning_chars += len(reasoning)
                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index")
                    if idx is None:
                        idx = len(calls) - 1 if (calls and not tc.get("id")) else len(calls)
                    slot = calls.setdefault(idx, {"id": "", "name": "", "args": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["args"] += fn["arguments"]
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
        if stripper:
            push(stripper.flush())
        text = "".join(text_parts)
        tool_calls = [ToolCallReq(c["id"] or f"call_{i}", c["name"], c["args"] or "{}")
                      for i, c in sorted(calls.items()) if c["name"]]
        return LLMResult(text, tool_calls, finish, self._usage(usage, messages, text, tool_calls),
                         ttft, time.monotonic() - started, reasoning_chars=reasoning_chars)

    def _from_json(self, data: dict, on_text, started) -> LLMResult:
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        if self.strip_think:
            stripper = ThinkStripper()
            text = stripper.feed(text) + stripper.flush()
        if text:
            on_text(text)
        calls = [ToolCallReq(tc.get("id") or f"call_{i}", (tc.get("function") or {}).get("name", ""),
                             (tc.get("function") or {}).get("arguments") or "{}")
                 for i, tc in enumerate(message.get("tool_calls") or [])]
        calls = [c for c in calls if c.name]
        elapsed = time.monotonic() - started
        return LLMResult(text, calls, choice.get("finish_reason"),
                         self._usage(data.get("usage"), [], text, calls), elapsed if text else None, elapsed)

    @staticmethod
    def _usage(raw: dict | None, messages: list[dict], text: str, calls: list[ToolCallReq]) -> Usage:
        if raw and raw.get("prompt_tokens") is not None:
            return Usage(int(raw.get("prompt_tokens") or 0), int(raw.get("completion_tokens") or 0))
        out = estimate_tokens(text + "".join(c.name + c.arguments for c in calls)) if (text or calls) else 0
        return Usage(estimate_message_tokens(messages) if messages else 0, out, estimated=True)
