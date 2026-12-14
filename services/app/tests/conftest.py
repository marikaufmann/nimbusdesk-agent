import os
import re
import uuid
from pathlib import Path

import psycopg
import pytest
from qdrant_client import QdrantClient

from app.knowledge.embedders import HashEmbedder
from app.knowledge.index import KnowledgeIndex
from app.knowledge.models import Document, TrustedContext

ROOT = Path(os.environ.get("NIMBUS_REPO_ROOT") or Path(__file__).resolve().parents[3])
DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://nimbus@127.0.0.1:54329/nimbus_test")

ALICE = TrustedContext("alice", "aurora", "user")
OLGA = TrustedContext("olga", "aurora", "operator")
BORIS = TrustedContext("boris", "borealis", "user")


def load_corpus() -> list[Document]:
    import json
    lines = (ROOT / "data" / "knowledge.jsonl").read_text(encoding="utf-8").splitlines()
    return [Document.from_dict(json.loads(x)) for x in lines if x.strip()]


@pytest.fixture(scope="session", autouse=True)
def _postgres_available():
    try:
        psycopg.connect(DATABASE_URL, connect_timeout=3).close()
    except Exception as e:
        pytest.exit(f"PostgreSQL для тестов недоступен ({DATABASE_URL}): {e}", returncode=2)


@pytest.fixture
def corpus():
    return load_corpus()


@pytest.fixture
def qdrant():
    client = QdrantClient(":memory:")
    yield client
    client.close()


@pytest.fixture
def make_index(qdrant, request):
    created = []
    name = "t_" + re.sub(r"[^a-z0-9]+", "_", request.node.name.lower())[:20] + uuid.uuid4().hex[:6]

    def factory(**kw):
        kw.setdefault("embedder", HashEmbedder(384))
        idx = KnowledgeIndex(DATABASE_URL, qdrant, corpus=kw.pop("corpus", name), **kw)
        created.append(idx)
        return idx

    yield factory
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        for idx in created:
            conn.execute(f"DROP SCHEMA IF EXISTS {idx.schema} CASCADE")


@pytest.fixture
def index(make_index, corpus):
    idx = make_index()
    idx.ingest(corpus)
    return idx


def doc_ids(result):
    return [h.document_id for h in result.hits]


@pytest.fixture
def cfg():
    from app.settings import load_config
    return load_config("baseline")


@pytest.fixture(scope="session")
def storage():
    from app.storage import Storage
    s = Storage(DATABASE_URL, stale_after_s=300)
    s.ensure_schema()
    return s


@pytest.fixture
def fake_domain():
    from fakes import FakeDomain
    return FakeDomain(ROOT / "data" / "service_state.json")


@pytest.fixture
def ns():
    return "t" + uuid.uuid4().hex[:12]


@pytest.fixture
def memory(index, cfg):
    from app.memory import Memory
    mem = Memory.from_config(cfg, DATABASE_URL, index.qdrant, index.embedder)
    mem.collection = "mem_" + uuid.uuid4().hex[:10]
    mem.ensure_schema()
    return mem


@pytest.fixture
def make_app(cfg, index, storage, fake_domain, memory):
    from fastapi.testclient import TestClient
    from fakes import TOKENS

    from app.auth import Auth
    from app.domain_client import DomainClient
    from app.identities import load_identities
    from app.main import create_app

    clients = []

    def factory(llm, *, limits=None, domain_retries=1):
        import dataclasses
        raw = dict(cfg.raw)
        if limits:
            raw["limits"] = {**raw["limits"], **limits}
        local_cfg = dataclasses.replace(cfg, raw=raw)
        env = {f"NIMBUS_TOKEN_{u.upper()}": t for u, t in TOKENS.items()}
        app = create_app(cfg=local_cfg, llm=llm, index=index, storage=storage,
                         domain=DomainClient("http://domain.test", retries=domain_retries,
                                             transport=fake_domain.transport()),
                         auth=Auth(load_identities(), env), memory=memory, test_mode=True)
        client = TestClient(app)
        clients.append(client)
        return client

    yield factory
    for c in clients:
        c.close()
