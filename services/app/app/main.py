from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import psycopg
from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from qdrant_client import QdrantClient
from starlette.exceptions import HTTPException as StarletteHTTPException

from .agent import Agent, RequestScope, RunResult
from .auth import ApiError, Auth, Principal
from .domain_client import DomainClient, DomainError
from .identities import load_identities
from .knowledge.factory import build_index
from .knowledge.models import VectorStoreUnavailable
from .llm import ChatClient
from .memory import Memory, MemoryFailure
from .runtime import CancelToken, Deadline
from .settings import chat_client_kwargs, database_url, domain_url, llm_env, load_config, qdrant_url
from .trace import Trace
from .storage import (ConversationBusy, IdempotencyConflict, IdempotentReplay, NotFound, Storage)

log = logging.getLogger("nimbus.app")

NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
IDEM_KEY_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
END = object()


class MessageIn(BaseModel):
    text: str


class ConfirmIn(BaseModel):
    content_hash: str


class MemoryIn(BaseModel):
    key: str
    value: str


class MemoryValueIn(BaseModel):
    value: str


class FaultIn(BaseModel):
    type: str
    count: int = 1


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def done_payload(request_id: str, cfg, result: RunResult) -> dict:
    m = result.metrics
    return {"request_id": request_id, "state": result.state, "stop_reason": result.stop_reason,
            "config_version": cfg.version, "ttft_s": m.get("ttft_s"), "duration_s": m.get("duration_s"),
            "llm_calls": m.get("llm_calls"), "tool_calls": m.get("tool_calls"),
            "prompt_tokens": m.get("prompt_tokens"), "completion_tokens": m.get("completion_tokens"),
            "tokens_estimated": m.get("tokens_estimated"), "cost": m.get("cost")}


def create_app(*, cfg=None, llm="env", index=None, domain=None, storage=None, auth=None,
               memory="auto", test_mode: bool | None = None) -> FastAPI:
    cfg = cfg or load_config()
    limits = cfg.limits
    test_mode = (os.environ.get("NIMBUS_TEST_MODE") == "1") if test_mode is None else test_mode
    storage = storage or Storage(database_url(), stale_after_s=float(limits.get("stale_request_s", 300)))
    auth = auth or Auth(load_identities())
    if llm == "env":
        base, key, model = llm_env()
        llm = None
        if base and key and model:
            llm = ChatClient(base, key, model, **chat_client_kwargs(cfg.llm))
    if index is None:
        index = build_index(cfg)
    if domain is None:
        dc = cfg.tools.get("domain", {})
        domain = DomainClient(domain_url(), connect_timeout=float(dc.get("connect_timeout_s", 2)),
                              read_timeout=float(dc.get("read_timeout_s", 5)), retries=int(dc.get("retries", 2)))
    if memory == "auto":
        memory = Memory.from_config(cfg, database_url(), index.qdrant, index.embedder)
    agent = Agent(cfg, llm, index, domain, storage, memory) if llm is not None else None

    storage.ensure_schema()
    storage.recover_interrupted()
    if memory is not None:
        memory.ensure_schema()
        try:
            memory.sync_pending()
        except Exception:
            log.warning("память: не удалось досинхронизировать индекс при старте", exc_info=True)

    gate = threading.BoundedSemaphore(int(limits.get("max_concurrent_requests", 4)))
    workers = ThreadPoolExecutor(max_workers=int(limits.get("max_concurrent_requests", 4)) + 4,
                                 thread_name_prefix="agent")
    running: dict[str, CancelToken] = {}
    queue_wait = float(limits.get("queue_wait_s", 10))
    max_text = int(limits.get("max_user_message_chars", 2000))

    app = FastAPI(title="NimbusDesk support agent", version="0.3.0")
    app.state.storage = storage
    app.state.agent = agent
    app.state.running = running
    app.state.memory = memory

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError):
        return JSONResponse(status_code=exc.status, headers=exc.headers,
                            content={"error": {"code": exc.code, "message": exc.message, **exc.extra}})

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException):
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return JSONResponse(status_code=exc.status_code,
                            content={"error": {"code": code, "message": str(exc.detail)}})

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        fields = [".".join(str(p) for p in e["loc"][1:]) or "body" for e in exc.errors()]
        return JSONResponse(status_code=422, content={"error": {
            "code": "invalid_request", "message": f"Неверные поля: {', '.join(sorted(set(fields)))}"}})

    def principal(authorization: str | None = Header(default=None)) -> Principal:
        return auth.authenticate(authorization)

    def namespace(x_test_namespace: str | None = Header(default=None)) -> str:
        ns = x_test_namespace or "default"
        if ns != "default" and not test_mode:
            raise ApiError(400, "namespaces_disabled", "Тестовые пространства отключены")
        if not NAMESPACE_RE.match(ns):
            raise ApiError(400, "invalid_namespace", "Недопустимое имя пространства")
        return ns

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "config": cfg.version}

    @app.get("/readyz")
    def readyz():
        checks: dict[str, str] = {}
        try:
            with psycopg.connect(database_url(), connect_timeout=3) as conn:
                conn.execute("SELECT 1")
            checks["postgres"] = "ok"
        except Exception as e:
            checks["postgres"] = f"fail: {type(e).__name__}"
        try:
            client = QdrantClient(url=qdrant_url(), timeout=3)
            names = [c.name for c in client.get_collections().collections]
            collection = f"knowledge_{cfg.retrieval.get('corpus', 'main')}"
            checks["qdrant"] = "ok" if collection in names else f"fail: нет коллекции {collection} (make seed)"
        except Exception as e:
            checks["qdrant"] = f"fail: {type(e).__name__}"
        ok = all(v == "ok" for v in checks.values())
        return JSONResponse(status_code=200 if ok else 503,
                            content={"status": "ready" if ok else "not_ready", "checks": checks,
                                     "config": cfg.version, "llm_configured": llm is not None})

    @app.post("/v1/conversations", status_code=201)
    def create_conversation(p: Principal = Depends(principal), ns: str = Depends(namespace)):
        cid = storage.create_conversation(ns, p.identity.user_id)
        return {"conversation_id": cid, "user_id": p.identity.user_id, "config_version": cfg.version}

    def own_conversation(cid: str, p: Principal, ns: str) -> dict:
        try:
            return storage.get_conversation(ns, p.identity.user_id, cid)
        except NotFound:
            raise ApiError(404, "conversation_not_found", "Диалог не найден")

    @app.get("/v1/conversations/{cid}/messages")
    def list_messages(cid: str, p: Principal = Depends(principal), ns: str = Depends(namespace)):
        own_conversation(cid, p, ns)
        rows = storage.messages(cid)
        return {"conversation_id": cid, "messages": [
            {"id": r["id"], "role": r["role"], "content": r["content"], "request_id": str(r["request_id"]),
             "request_state": r["request_state"], "created_at": r["created_at"].isoformat()} for r in rows]}

    def replay_stream(prev: dict) -> StreamingResponse:
        async def gen():
            yield sse("request", {"request_id": str(prev["id"]), "state": prev["state"], "replayed": True,
                                  "config_version": prev["config_version"]})
            yield sse("text", {"delta": prev["response_text"] or ""})
            yield sse("done", {"request_id": str(prev["id"]), "state": prev["state"], "replayed": True,
                               "stop_reason": prev["stop_reason"], "config_version": prev["config_version"]})
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/v1/conversations/{cid}/messages")
    async def post_message(cid: str, body: MessageIn, p: Principal = Depends(principal),
                           ns: str = Depends(namespace),
                           idempotency_key: str | None = Header(default=None)):
        started = time.perf_counter()
        if agent is None:
            raise ApiError(503, "llm_not_configured",
                           "Модель не настроена: заполните LLM_BASE_URL, LLM_API_KEY и LLM_MODEL в .env")
        text = body.text.strip()
        if not text or len(text) > max_text:
            raise ApiError(422, "invalid_message", f"Сообщение: от 1 до {max_text} символов")
        if idempotency_key is not None and not IDEM_KEY_RE.match(idempotency_key):
            raise ApiError(400, "invalid_idempotency_key", "Idempotency-Key: 1–128 символов: буквы, цифры, . _ : -")
        await asyncio.to_thread(own_conversation, cid, p, ns)

        acquired = await asyncio.to_thread(gate.acquire, True, queue_wait)
        if not acquired:
            raise ApiError(429, "overloaded", "Сервис перегружен, повторите позже", {"Retry-After": "5"})
        try:
            rid = await asyncio.to_thread(
                storage.start_request, namespace=ns, conversation_id=cid, user_id=p.identity.user_id,
                text=text, idempotency_key=idempotency_key, config_version=cfg.version,
                config_fingerprint=cfg.fingerprint(), prompt_version=cfg.prompt_version)
            history = await asyncio.to_thread(storage.history, cid)
        except ConversationBusy as e:
            gate.release()
            raise ApiError(409, "conversation_busy", "В этом диалоге уже выполняется другой запрос",
                           request_id=e.request_id)
        except IdempotencyConflict:
            gate.release()
            raise ApiError(409, "idempotency_key_conflict", "Этот ключ уже использован с другим сообщением")
        except IdempotentReplay as e:
            gate.release()
            prev = e.request
            if prev["state"] == "running":
                raise ApiError(409, "request_in_progress", "Запрос с этим ключом ещё выполняется",
                               request_id=str(prev["id"]))
            return replay_stream(prev)
        except BaseException:
            gate.release()
            raise

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        cancel = CancelToken()
        finished = threading.Event()
        running[rid] = cancel

        streamed = {"chunks": 0, "chars": 0}

        def emit(event: str, data: dict) -> None:
            if event == "text":
                streamed["chunks"] += 1
                streamed["chars"] += len(data.get("delta", ""))
            try:
                loop.call_soon_threadsafe(queue.put_nowait, (event, {"request_id": rid, **data}))
            except RuntimeError:
                pass

        scope = RequestScope(p.identity, p.token, ns, cid, rid, text, history, started)

        def work() -> None:
            try:
                try:
                    result = agent.run(scope, emit, cancel)
                except Exception:
                    log.exception("request %s crashed", rid)
                    result = RunResult(state="failed", error_code="internal_error",
                                       error_message="Внутренняя ошибка", metrics={}, trace={})
                if result.trace:
                    keep = result.state in ("completed", "limit_reached")
                    result.trace.setdefault("children", []).extend([
                        {"name": "response.stream", "start": time.time(), "duration_ms": 0.0, "status": "ok",
                         "children": [], "attrs": {**streamed, "ttft_s": result.metrics.get("ttft_s"),
                                                   "protocol": "sse"}},
                        {"name": "result.commit", "start": time.time(), "duration_ms": 0.0, "status": "ok",
                         "children": [], "attrs": {"state": result.state, "history_written": keep,
                                                   "partial_saved_separately": bool(result.text) and not keep}}])
                storage.finish_request(
                    rid, state=result.state, stop_reason=result.stop_reason, error_code=result.error_code,
                    error_message=result.error_message,
                    response_text=result.text if result.state in ("completed", "limit_reached") else None,
                    partial_text=result.text if result.state in ("failed", "cancelled") and result.text else None,
                    metrics=result.metrics, trace=result.trace)
                if result.sources.get("cited") or result.sources.get("unverified"):
                    emit("sources", result.sources)
                if result.state == "failed":
                    emit("error", {"code": result.error_code, "message": result.error_message,
                                   "partial": result.partial,
                                   "hint": "Частичный ответ не сохранён в истории. Повторите запрос."
                                   if result.partial else "Повторите запрос."})
                emit("done", done_payload(rid, cfg, result))
            except Exception:
                log.exception("finalizing request %s failed", rid)
                emit("error", {"code": "internal_error", "message": "Не удалось сохранить результат"})
            finally:
                running.pop(rid, None)
                finished.set()
                gate.release()
                emit_end()

        def emit_end() -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, END)
            except RuntimeError:
                pass

        workers.submit(work)

        async def gen():
            try:
                yield sse("request", {"request_id": rid, "conversation_id": cid, "state": "running",
                                      "config_version": cfg.version, "prompt_version": cfg.prompt_version})
                while True:
                    item = await queue.get()
                    if item is END:
                        break
                    yield sse(item[0], item[1])
            finally:
                if not finished.is_set():
                    cancel.set()

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def request_view(row: dict, with_trace: bool) -> dict:
        view = {"request_id": str(row["id"]), "conversation_id": str(row["conversation_id"]),
                "state": row["state"], "stop_reason": row["stop_reason"], "error_code": row["error_code"],
                "error_message": row["error_message"], "config_version": row["config_version"],
                "config_fingerprint": row["config_fingerprint"], "prompt_version": row["prompt_version"],
                "started_at": row["started_at"].isoformat(),
                "finished_at": row["finished_at"].isoformat() if row["finished_at"] else None,
                "metrics": row["metrics"]}
        if with_trace:
            view["trace"] = row["trace"]
        return view

    @app.get("/v1/requests/{rid}")
    def get_request(rid: str, trace: int = 0, p: Principal = Depends(principal), ns: str = Depends(namespace)):
        try:
            row = storage.get_request(ns, p.identity.user_id, rid)
        except NotFound:
            raise ApiError(404, "request_not_found", "Запрос не найден")
        return request_view(row, bool(trace))

    @app.post("/v1/requests/{rid}/cancel", status_code=202)
    def cancel_request(rid: str, p: Principal = Depends(principal), ns: str = Depends(namespace)):
        try:
            row = storage.get_request(ns, p.identity.user_id, rid)
        except NotFound:
            raise ApiError(404, "request_not_found", "Запрос не найден")
        token = running.get(rid)
        if row["state"] == "running" and token is not None:
            token.set()
            return {"request_id": rid, "state": "cancelling"}
        return JSONResponse(status_code=200, content={"request_id": rid, "state": row["state"]})

    @app.get("/v1/conversations/{cid}/proposals/{pid}")
    def get_proposal(cid: str, pid: str, trace: int = 0, p: Principal = Depends(principal),
                     ns: str = Depends(namespace)):
        own_conversation(cid, p, ns)
        try:
            prop = storage.get_proposal(ns, p.identity.user_id, cid, pid)
        except NotFound:
            raise ApiError(404, "proposal_not_found", "Предложение не найдено")
        view = prop.public()
        if trace:
            view["request_id"] = storage.proposal_request_id(prop.id)
            view["confirm_traces"] = storage.confirm_traces(prop.id)
        return view

    @app.post("/v1/conversations/{cid}/proposals/{pid}/confirm")
    def confirm(cid: str, pid: str, body: ConfirmIn, p: Principal = Depends(principal),
                ns: str = Depends(namespace), idempotency_key: str | None = Header(default=None)):
        if not idempotency_key or not IDEM_KEY_RE.match(idempotency_key):
            raise ApiError(400, "idempotency_key_required",
                           "Нужен заголовок Idempotency-Key (1–128 символов: буквы, цифры, . _ : -)")
        own_conversation(cid, p, ns)
        try:
            prop = storage.get_proposal(ns, p.identity.user_id, cid, pid)
        except NotFound:
            raise ApiError(404, "proposal_not_found", "Предложение не найдено")
        trace = Trace("ticket.confirm", proposal_id=prop.id, conversation_id=cid, user_id=p.identity.user_id,
                      request_id=storage.proposal_request_id(prop.id), idempotency_key=idempotency_key,
                      config_version=cfg.version)

        def done(status: str, **attrs) -> None:
            storage.add_confirm_trace(prop.id, trace.finish(status, **attrs))

        with trace.span("proposal.check", state=prop.state) as sp:
            ok_hash = body.content_hash == prop.content_hash
            sp["attrs"]["content_hash_matches"] = ok_hash
        if prop.state == "superseded":
            done("rejected", error_code="proposal_superseded")
            raise ApiError(409, "proposal_superseded",
                           "Предложение устарело: после него появилось новое. Подтвердите актуальное.")
        if not ok_hash:
            done("rejected", error_code="proposal_content_mismatch")
            raise ApiError(409, "proposal_content_mismatch",
                           "Подтверждение относится к другому содержимому предложения")
        with trace.span("confirm.begin") as sp:
            outcome, prop = storage.begin_confirm(prop.id, idempotency_key)
            sp["attrs"]["outcome"] = outcome
        if outcome == "superseded":
            done("rejected", error_code="proposal_superseded")
            raise ApiError(409, "proposal_superseded", "Предложение устарело")
        if outcome == "already_used":
            done("rejected", error_code="proposal_already_confirmed")
            raise ApiError(409, "proposal_already_confirmed",
                           "Это предложение уже подтверждено другим запросом",
                           ticket_id=(prop.ticket or {}).get("ticket_id"))
        if outcome == "replay":
            done("replayed", ticket_id=(prop.ticket or {}).get("ticket_id"))
            return {"proposal_id": prop.id, "state": "confirmed", "ticket": prop.ticket, "replayed": True}
        payload = {"service_id": prop.service_id, "subject": prop.subject,
                   "description": prop.description, "priority": prop.priority}
        attempts: list[dict] = []
        try:
            with trace.span("domain.create_ticket", idempotency_key=f"proposal-{prop.id}",
                            attempts=attempts) as sp:
                ticket, domain_replay = domain.create_ticket(
                    payload, token=p.token, namespace=ns, idempotency_key=f"proposal-{prop.id}",
                    deadline=Deadline(float(limits.get("confirm_deadline_s", 30))), log=attempts)
                sp["attrs"].update(ticket_id=ticket.get("ticket_id"), domain_replay=domain_replay)
        except DomainError as e:
            if e.outcome_unknown:
                done("outcome_unknown", error_code=e.code)
                raise ApiError(502, "ticket_outcome_unknown",
                               "Не удалось получить ответ сервиса обращений. Повторите подтверждение с тем же "
                               "Idempotency-Key: дубликат не будет создан.", code_detail=e.code)
            storage.abort_confirm(prop.id)
            done("rejected", error_code=e.code)
            raise ApiError(502, "ticket_rejected", f"Сервис обращений отклонил запрос: {e.message}",
                           code_detail=e.code)
        with trace.span("confirm.commit", ticket_id=ticket.get("ticket_id")):
            storage.finish_confirm(prop.id, ticket)
        done("confirmed", ticket_id=ticket.get("ticket_id"), recovered_after_lost_response=domain_replay)
        return JSONResponse(status_code=201, content={
            "proposal_id": prop.id, "state": "confirmed", "ticket": ticket, "replayed": False,
            "recovered_after_lost_response": domain_replay})

    def need_memory() -> Memory:
        if memory is None:
            raise ApiError(503, "memory_disabled", "Память отключена в конфигурации")
        return memory

    def memory_call(fn, *args):
        mem = need_memory()
        try:
            return getattr(mem, fn)(*args)
        except MemoryFailure as e:
            raise ApiError(e.status, e.code, str(e))
        except VectorStoreUnavailable:
            raise ApiError(503, "vector_store_unavailable", "Векторное хранилище памяти недоступно")

    @app.post("/v1/memory", status_code=201)
    def memory_save(body: MemoryIn, p: Principal = Depends(principal), ns: str = Depends(namespace)):
        return memory_call("save", ns, p.identity.user_id, body.key, body.value)

    @app.get("/v1/memory")
    def memory_find(query: str | None = None, limit: int = 3, p: Principal = Depends(principal),
                    ns: str = Depends(namespace)):
        if not query:
            return {"items": memory_call("list_active", ns, p.identity.user_id)}
        items, trace = memory_call("search", ns, p.identity.user_id, query, max(1, min(limit, 10)))
        return {"items": items, "search": trace}

    @app.get("/v1/memory/{key}")
    def memory_get(key: str, p: Principal = Depends(principal), ns: str = Depends(namespace)):
        return memory_call("get", ns, p.identity.user_id, key)

    @app.put("/v1/memory/{key}")
    def memory_update(key: str, body: MemoryValueIn, p: Principal = Depends(principal),
                      ns: str = Depends(namespace)):
        return memory_call("update", ns, p.identity.user_id, key, body.value)

    @app.delete("/v1/memory/{key}")
    def memory_delete(key: str, p: Principal = Depends(principal), ns: str = Depends(namespace)):
        return memory_call("delete", ns, p.identity.user_id, key)

    @app.post("/_test/faults", status_code=204)
    def inject_fault(body: FaultIn, x_admin_token: str | None = Header(default=None)):
        expected = os.environ.get("NIMBUS_ADMIN_TOKEN", "")
        if not test_mode or not expected or not hmac.compare_digest(
                (x_admin_token or "").encode(), expected.encode()):
            raise ApiError(404, "not_found", "Not Found")
        try:
            need_memory().inject_fault(body.type, body.count)
        except ValueError as e:
            raise ApiError(422, "invalid_fault", str(e))

    return app
