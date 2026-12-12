from __future__ import annotations

import hmac
import os
from dataclasses import dataclass

from .knowledge.models import TrustedContext


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict | None = None, **extra):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.headers = headers or {}
        self.extra = extra


@dataclass(frozen=True)
class Principal:
    identity: TrustedContext
    token: str


class Auth:
    def __init__(self, identities: dict[str, TrustedContext], env=None):
        env = os.environ if env is None else env
        self._by_token: dict[str, TrustedContext] = {}
        for user_id, ctx in identities.items():
            value = env.get(f"NIMBUS_TOKEN_{user_id.upper()}", "")
            if value:
                self._by_token[value] = ctx

    def authenticate(self, authorization: str | None) -> Principal:
        scheme, _, token = (authorization or "").partition(" ")
        found = None
        if scheme.lower() == "bearer" and token:
            for known, ctx in self._by_token.items():
                if hmac.compare_digest(known.encode(), token.encode()):
                    found = ctx
        if found is None:
            raise ApiError(401, "unauthorized", "Нужен действительный токен", {"WWW-Authenticate": "Bearer"})
        return Principal(found, token)
