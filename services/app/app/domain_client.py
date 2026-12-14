from __future__ import annotations

import random
import time

import httpx

from .runtime import CancelToken, Deadline


class DomainError(Exception):
    def __init__(self, code: str, message: str, *, status: int | None = None,
                 retryable: bool = False, outcome_unknown: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.retryable = retryable
        self.outcome_unknown = outcome_unknown
        self.attempts = 1


RETRY_STATUSES = {502, 503, 504}


class DomainClient:
    def __init__(self, base_url: str, *, connect_timeout: float = 2.0, read_timeout: float = 5.0,
                 retries: int = 2, transport=None):
        self.base_url = base_url.rstrip("/")
        self.retries = retries
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=connect_timeout, read=read_timeout, write=5.0, pool=5.0),
            transport=transport)

    def _headers(self, token: str, namespace: str, extra: dict | None = None) -> dict:
        headers = {"Authorization": f"Bearer {token}"}
        if namespace != "default":
            headers["X-Test-Namespace"] = namespace
        headers.update(extra or {})
        return headers

    def _send(self, method: str, path: str, *, token: str, namespace: str, deadline: Deadline,
              cancel: CancelToken | None = None, json_body: dict | None = None,
              extra_headers: dict | None = None, is_write: bool = False,
              log: list | None = None) -> httpx.Response:
        attempt = 0
        log = log if log is not None else []
        while True:
            attempt += 1
            error: DomainError
            try:
                resp = self._client.request(method, self.base_url + path, json=json_body,
                                            headers=self._headers(token, namespace, extra_headers))
                if resp.status_code not in RETRY_STATUSES:
                    log.append({"attempt": attempt, "status": resp.status_code,
                                "replay": resp.headers.get("idempotent-replay") == "true"})
                    return resp
                error = DomainError("domain_unavailable", f"сервис вернул {resp.status_code}",
                                    status=resp.status_code, retryable=True, outcome_unknown=is_write)
                retry_after = resp.headers.get("retry-after")
            except httpx.TimeoutException:
                error = DomainError("domain_timeout", "сервис не ответил вовремя", retryable=True,
                                    outcome_unknown=is_write)
                retry_after = None
            except httpx.TransportError:
                error = DomainError("domain_unavailable", "соединение с сервисом прервано",
                                    retryable=True, outcome_unknown=is_write)
                retry_after = None
            error.attempts = attempt
            log.append({"attempt": attempt, "error": error.code, "status": error.status,
                        "outcome_unknown": error.outcome_unknown})
            if attempt > self.retries:
                raise error
            try:
                wait = min(float(retry_after), 2.0) if retry_after else 0.2 * 2 ** (attempt - 1)
            except ValueError:
                wait = 0.2 * 2 ** (attempt - 1)
            wait += random.uniform(0, 0.05)
            log[-1]["wait_s"] = round(wait, 3)
            if wait >= deadline.remaining():
                raise error
            if cancel is not None:
                if cancel.wait(wait):
                    raise error
            else:
                time.sleep(wait)

    @staticmethod
    def _raise_for_error(resp: httpx.Response) -> None:
        if resp.status_code < 400:
            return
        try:
            err = resp.json().get("error", {})
        except Exception:
            err = {}
        raise DomainError(err.get("code", "http_error"), err.get("message", f"HTTP {resp.status_code}"),
                          status=resp.status_code)

    def get(self, path: str, *, token: str, namespace: str, deadline: Deadline,
            cancel: CancelToken | None = None) -> dict:
        resp = self._send("GET", path, token=token, namespace=namespace, deadline=deadline, cancel=cancel)
        self._raise_for_error(resp)
        return resp.json()

    def create_ticket(self, payload: dict, *, token: str, namespace: str, idempotency_key: str,
                      deadline: Deadline, cancel: CancelToken | None = None,
                      log: list | None = None) -> tuple[dict, bool]:
        resp = self._send("POST", "/v1/tickets", token=token, namespace=namespace, deadline=deadline,
                          cancel=cancel, json_body=payload,
                          extra_headers={"Idempotency-Key": idempotency_key}, is_write=True, log=log)
        self._raise_for_error(resp)
        return resp.json(), resp.headers.get("idempotent-replay") == "true"
