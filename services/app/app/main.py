from __future__ import annotations

import psycopg
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from qdrant_client import QdrantClient

from .settings import database_url, load_config, qdrant_url


def create_app() -> FastAPI:
    app = FastAPI(title="NimbusDesk support agent", version="0.2.0")
    cfg = load_config()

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
                                     "config": cfg.version})

    return app
