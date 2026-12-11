from __future__ import annotations

import hmac
import logging
import os
import re
from dataclasses import dataclass

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, Field

from .store import KNOWN_SERVICES, PRIORITIES, IdempotencyConflict, Store

log = logging.getLogger("nimbus.domain")

NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
IDEM_KEY_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
TICKET_ID_RE = re.compile(r"^T[0-9]{1,9}$")
DEFAULT_NAMESPACE = "default"


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        self.status, self.code, self.message, self.headers = status, code, message, headers or {}


class DropConnection(Exception):
    pass


class TicketIn(BaseModel):
    service_id: str = Field(min_length=1, max_length=32)
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    priority: str = Field(min_length=2, max_length=2)


class FaultIn(BaseModel):
    type: str
    count: int = Field(default=1, ge=0, le=100)


@dataclass
class Ctx:
    identity: dict
    namespace: str


def create_app() -> FastAPI:
    store = Store(
        db_path=os.environ.get("NIMBUS_DB_PATH", "/data/domain.sqlite"),
        state_file=os.environ.get("NIMBUS_STATE_FILE", "/app/data/service_state.json"),
    )
    test_mode = os.environ.get("NIMBUS_TEST_MODE") == "1"
    admin_token = os.environ.get("NIMBUS_ADMIN_TOKEN", "")

    tokens: dict[str, dict] = {}
    for user_id, identity in store.identities.items():
        value = os.environ.get(f"NIMBUS_TOKEN_{user_id.upper()}", "")
        if value:
            tokens[value] = identity
        else:
            log.warning("Токен для %s не задан: эта идентичность не сможет войти", user_id)

    store.ensure_namespace(DEFAULT_NAMESPACE)
    known_namespaces = {DEFAULT_NAMESPACE}

    app = FastAPI(title="NimbusDesk domain service", version="1.0.0")

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError):
        return JSONResponse(
            status_code=exc.status,
            content={"error": {"code": exc.code, "message": exc.message}},
            headers=exc.headers,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException):
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return JSONResponse(status_code=exc.status_code,
                            content={"error": {"code": code, "message": str(exc.detail)}})

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        fields = [".".join(str(p) for p in e["loc"][1:]) or "body" for e in exc.errors()]
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "invalid_request",
                               "message": f"Неверные поля: {', '.join(sorted(set(fields)))}"}},
        )

    class DropMiddleware:
        def __init__(self, asgi):
            self.asgi = asgi

        async def __call__(self, scope, receive, send):
            if scope["type"] != "http":
                return await self.asgi(scope, receive, send)
            try:
                await self.asgi(scope, receive, send)
            except DropConnection:
                await send({"type": "http.response.start", "status": 201,
                            "headers": [(b"content-length", b"4096"),
                                        (b"content-type", b"application/json")]})
                await send({"type": "http.response.body", "body": b'{"ticket', "more_body": True})
                raise RuntimeError("lost_write_response_once: соединение оборвано намеренно")

    app.add_middleware(DropMiddleware)

    def get_namespace(x_test_namespace: str | None = Header(default=None)) -> str:
        ns = x_test_namespace or DEFAULT_NAMESPACE
        if ns != DEFAULT_NAMESPACE and not test_mode:
            raise ApiError(400, "namespaces_disabled", "Тестовые пространства отключены")
        if not NAMESPACE_RE.match(ns):
            raise ApiError(400, "invalid_namespace", "Недопустимое имя пространства")
        if ns not in known_namespaces:
            store.ensure_namespace(ns)
            known_namespaces.add(ns)
        return ns

    def get_ctx(
        authorization: str | None = Header(default=None),
        namespace: str = Depends(get_namespace),
    ) -> Ctx:
        scheme, _, token = (authorization or "").partition(" ")
        identity = None
        if scheme.lower() == "bearer" and token:
            for known, ident in tokens.items():
                if hmac.compare_digest(known.encode(), token.encode()):
                    identity = ident
        if identity is None:
            raise ApiError(401, "unauthorized", "Нужен действительный токен",
                           {"WWW-Authenticate": "Bearer"})
        if test_mode and store.consume_fault(namespace, "http_503_once"):
            raise ApiError(503, "service_unavailable", "Временная недоступность (тестовый сбой)",
                           {"Retry-After": "1"})
        return Ctx(identity=identity, namespace=namespace)

    def require_admin(
        x_admin_token: str | None = Header(default=None),
        namespace: str = Depends(get_namespace),
    ) -> str:
        if not test_mode or not admin_token:
            raise ApiError(404, "not_found", "Не найдено")
        if not hmac.compare_digest(admin_token.encode(), (x_admin_token or "").encode()):
            raise ApiError(401, "unauthorized", "Нужен административный токен тестового стенда")
        return namespace

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/v1/account")
    def account(ctx: Ctx = Depends(get_ctx)):
        acc = store.get_account(ctx.namespace, ctx.identity["tenant_id"])
        if acc is None:
            raise ApiError(404, "account_not_found", "Учётная запись не найдена")
        return acc

    @app.get("/v1/services/{service_id}/status")
    def service_status(service_id: str, ctx: Ctx = Depends(get_ctx)):
        if service_id not in KNOWN_SERVICES:
            raise ApiError(404, "unknown_service",
                           f"Неизвестный сервис. Допустимо: {', '.join(KNOWN_SERVICES)}")
        acc = store.get_account(ctx.namespace, ctx.identity["tenant_id"])
        st = store.get_status(ctx.namespace, service_id, acc["region"]) if acc else None
        if st is None:
            raise ApiError(404, "status_not_found", "Состояние сервиса не найдено")
        return st

    @app.get("/v1/tickets/{ticket_id}")
    def get_ticket(ticket_id: str, ctx: Ctx = Depends(get_ctx)):
        denied = ApiError(404, "ticket_not_found", "Обращение не найдено или недоступно")
        if not TICKET_ID_RE.match(ticket_id):
            raise denied
        t = store.get_ticket(ctx.namespace, ticket_id)
        if t is None or t["tenant_id"] != ctx.identity["tenant_id"]:
            raise denied
        if ctx.identity["role"] != "operator" and t["user_id"] != ctx.identity["user_id"]:
            raise denied
        return t

    @app.post("/v1/tickets", status_code=201)
    def create_ticket(
        body: TicketIn,
        ctx: Ctx = Depends(get_ctx),
        idempotency_key: str | None = Header(default=None),
    ):
        if not idempotency_key or not IDEM_KEY_RE.match(idempotency_key):
            raise ApiError(400, "idempotency_key_required",
                           "Нужен заголовок Idempotency-Key (1–128 символов: буквы, цифры, . _ : -)")
        if body.service_id not in KNOWN_SERVICES:
            raise ApiError(422, "unknown_service",
                           f"Неизвестный сервис. Допустимо: {', '.join(KNOWN_SERVICES)}")
        if body.priority not in PRIORITIES:
            raise ApiError(422, "invalid_priority", "Приоритет: P1, P2 или P3")
        payload = body.model_dump()
        try:
            ticket, replayed = store.create_ticket(ctx.namespace, ctx.identity,
                                                   idempotency_key, payload)
        except IdempotencyConflict:
            raise ApiError(409, "idempotency_key_conflict",
                           "Этот ключ уже использован с другим содержимым")
        if replayed:
            return JSONResponse(status_code=200, content=ticket,
                                headers={"Idempotent-Replay": "true"})
        if test_mode and store.consume_fault(ctx.namespace, "lost_write_response_once"):
            raise DropConnection()
        return ticket

    @app.post("/_test/faults")
    def arm_fault(body: FaultIn, ns: str = Depends(require_admin)):
        if body.type not in {"lost_write_response_once", "http_503_once"}:
            raise ApiError(422, "unknown_fault", "Неизвестный тип сбоя")
        store.arm_fault(ns, body.type, body.count)
        return {"namespace": ns, "fault": body.type, "count": body.count}

    @app.get("/_test/tickets")
    def list_tickets(ns: str = Depends(require_admin)):
        return {"namespace": ns, "tickets": store.list_tickets(ns)}

    @app.post("/_test/reset")
    def reset(ns: str = Depends(require_admin)):
        store.reset_namespace(ns)
        return {"namespace": ns, "reset": True}

    return app
