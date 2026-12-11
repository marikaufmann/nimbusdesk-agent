import os
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

ROOT = Path(os.environ.get("NIMBUS_REPO_ROOT") or Path(__file__).resolve().parents[3])
TOKENS = {"alice": "tok-alice", "anton": "tok-anton", "olga": "tok-olga", "boris": "tok-boris"}
ADMIN = "tok-admin"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, db_path):
        os.environ.update({
            "NIMBUS_DB_PATH": str(db_path),
            "NIMBUS_STATE_FILE": str(ROOT / "data" / "service_state.json"),
            "NIMBUS_TEST_MODE": "1",
            "NIMBUS_ADMIN_TOKEN": ADMIN,
            **{f"NIMBUS_TOKEN_{u.upper()}": t for u, t in TOKENS.items()},
        })
        from app.main import create_app
        self.port = _free_port()
        config = uvicorn.Config(create_app, factory=True, host="127.0.0.1", port=self.port,
                                log_level="critical")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self):
        self.thread.start()
        for _ in range(100):
            try:
                httpx.get(f"http://127.0.0.1:{self.port}/healthz", timeout=0.5)
                return
            except httpx.HTTPError:
                time.sleep(0.05)
        raise RuntimeError("server did not start")

    def stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=5)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


@pytest.fixture(scope="session")
def server(tmp_path_factory):
    s = Server(tmp_path_factory.mktemp("db") / "domain.sqlite")
    s.start()
    yield s
    s.stop()


@pytest.fixture
def ns(request):
    import re
    return "t-" + re.sub(r"[^a-z0-9]+", "-", request.node.name.lower())[:50]


@pytest.fixture
def api(server, ns):
    class Api:
        base = server.url

        def call(self, method, path, user=None, headers=None, **kw):
            h = {"X-Test-Namespace": ns, **(headers or {})}
            if user:
                h["Authorization"] = f"Bearer {TOKENS[user]}"
            return httpx.request(method, self.base + path, headers=h, timeout=5, **kw)

        def get(self, path, user=None, **kw):
            return self.call("GET", path, user, **kw)

        def create(self, user, key, **fields):
            body = {"service_id": "upload", "subject": "Медленная загрузка",
                    "description": "Файл report.csv грузится долго", "priority": "P2", **fields}
            return self.call("POST", "/v1/tickets", user, headers={"Idempotency-Key": key}, json=body)

        def admin(self, method, path, **kw):
            return self.call(method, path, headers={"X-Admin-Token": ADMIN}, **kw)

        def tickets(self):
            return self.admin("GET", "/_test/tickets").json()["tickets"]

    return Api()
