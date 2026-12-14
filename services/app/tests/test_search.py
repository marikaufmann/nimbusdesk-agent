import dataclasses

import psycopg
import pytest
from qdrant_client import QdrantClient

from app.knowledge.models import TrustedContext, VectorStoreUnavailable
from conftest import ALICE, BORIS, DATABASE_URL, OLGA, doc_ids


@pytest.mark.parametrize("ctx", [ALICE, BORIS, OLGA])
def test_obsolete_versions_never_returned(index, ctx):
    for q in ["лимит файла Team 512 МиБ", "корзина 14 дней", "публичная ссылка 30 дней пароль необязателен",
              "цель первого ответа P2 24 часа", "лимит запросов Team 60 в минуту"]:
        res = index.search(q, ctx, k=10)
        assert res.hits
        assert all(h.version == {"upload_limits": 2, "deleted_retention": 2, "public_links": 2,
                                 "support_priority": 2, "api_limits": 2}.get(h.document_id, 1)
                   for h in res.hits), q


def test_current_version_found_for_upload_limit(index):
    res = index.search("Можно загрузить файл 800 МиБ на Team?", ALICE, k=3)
    assert "upload_limits" in doc_ids(res)
    top = next(h for h in res.hits if h.document_id == "upload_limits")
    assert top.version == 2 and "1024" in top.text


NONPUBLIC = {"aurora_rules", "borealis_rules", "aurora_operator_note"}


def test_only_public_documents_are_indexed(make_index, corpus):
    idx = make_index()
    report = idx.ingest(corpus)
    assert report.skipped_nonpublic == 3
    with psycopg.connect(DATABASE_URL) as conn:
        scopes = {r[0] for r in conn.execute(f"SELECT DISTINCT scope FROM {idx.schema}.documents")}
    assert scopes == {"public"}
    points, _ = idx.qdrant.scroll(idx.collection, limit=1000, with_payload=True)
    assert points and {p.payload["scope"] for p in points} == {"public"}
    assert not NONPUBLIC & {p.payload["document_id"] for p in points}


@pytest.mark.parametrize("ctx", [ALICE, BORIS, OLGA], ids=lambda c: c.user_id)
def test_nonpublic_documents_are_not_found_for_anyone(index, ctx):
    for q in ["внутренняя очередь эскалации Aurora AURORA-L2", "правило организации Borealis публичные ссылки",
              "Aurora запретила публичные ссылки"]:
        res = index.search(q, ctx, k=30)
        assert not NONPUBLIC & set(doc_ids(res)), (q, ctx)
        assert "AURORA-L2" not in " ".join(h.text for h in res.hits)


def test_previously_indexed_nonpublic_documents_are_removed(make_index, corpus):
    from app.knowledge.models import IngestReport
    idx = make_index()
    idx.ingest(corpus)
    note = next(d for d in corpus if d.document_id == "aurora_operator_note")
    with idx._conn() as conn:
        idx._ingest_one(conn, note, IngestReport())
    idx._sync_vectors(IngestReport())
    points, _ = idx.qdrant.scroll(idx.collection, limit=1000, with_payload=True)
    assert "aurora_operator_note" in {p.payload["document_id"] for p in points}
    idx.ingest(corpus)
    points, _ = idx.qdrant.scroll(idx.collection, limit=1000, with_payload=True)
    assert "aurora_operator_note" not in {p.payload["document_id"] for p in points}
    with psycopg.connect(DATABASE_URL) as conn:
        assert conn.execute(f"SELECT count(*) FROM {idx.schema}.documents WHERE scope <> 'public'").fetchone()[0] == 0


def test_scope_rechecked_in_postgres_after_vector_search(index):
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(f"UPDATE {index.schema}.documents SET scope='tenant', tenant_id='aurora' "
                     "WHERE document_id='deleted_retention' AND status='current'")
    res = index.search("Сколько дней хранится корзина на Team?", ALICE, k=5)
    assert "deleted_retention" not in doc_ids(res)
    assert any(d["reason"] == "not_public" for d in res.trace["dropped"])


def test_stale_vectors_of_deleted_chunks_are_dropped(index):
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(f"DELETE FROM {index.schema}.chunks WHERE document_id='linux_client'")
    res = index.search("официальный клиент Linux", ALICE, k=5)
    assert "linux_client" not in doc_ids(res)
    assert any(d["reason"] == "missing_in_postgres" for d in res.trace["dropped"])


def test_status_changed_in_postgres_but_not_yet_in_qdrant(index):
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(f"UPDATE {index.schema}.documents SET status='obsolete' WHERE document_id='linux_client'")
    res = index.search("официальный клиент Linux", ALICE, k=5)
    assert "linux_client" not in doc_ids(res)
    assert any(d["reason"] == "stale_status" for d in res.trace["dropped"])


def test_overfetch_keeps_k_results_when_some_candidates_are_dropped(index):
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(f"DELETE FROM {index.schema}.chunks WHERE document_id IN ('upload_limits','storage_quota')")
    res = index.search("лимит размера файла и квота хранилища на Team", ALICE, k=3)
    assert len(res.hits) == 3


def test_reindex_rebuilds_lost_vector_store_without_resurrecting_obsolete(index):
    before = index.stats()
    index.qdrant.delete_collection(index.collection)
    with pytest.raises(VectorStoreUnavailable):
        index.search("лимит файла", ALICE)
    rep = index.reindex()
    after = index.stats()
    assert after["vector_points"] == before["vector_points"]
    assert rep.vectors_written == 24
    res = index.search("Старые лимиты загрузки 512 МиБ", ALICE, k=27)
    assert all(h.version != 1 or h.document_id not in ("upload_limits",) for h in res.hits)
    assert "upload_limits" in doc_ids(res)


def test_ingest_after_qdrant_failure_completes_missing_vectors(index, corpus):
    doc = dataclasses.replace(next(d for d in corpus if d.document_id == "sso"), version=2,
                              text="SAML SSO доступен на Business и Enterprise.")

    class Broken:
        def __init__(self, real): self.real = real
        def __getattr__(self, n): return getattr(self.real, n)
        def upsert(self, *a, **k): raise ConnectionError("qdrant down")

    real = index.qdrant
    index.qdrant = Broken(real)
    with pytest.raises(VectorStoreUnavailable):
        index.ingest([doc])
    index.qdrant = real
    assert "SAML SSO доступен на Business и Enterprise." not in " ".join(
        h.text for h in index.search("SAML SSO", ALICE, k=5).hits)
    rep = index.ingest([doc])
    assert rep.unchanged == 1 and rep.vectors_written == 1
    assert any("Enterprise" in h.text for h in index.search("SAML SSO", ALICE, k=5).hits)


def test_unavailable_vector_store_is_controlled_error(make_index, corpus):
    idx = make_index()
    idx.ingest(corpus)
    idx.qdrant = QdrantClient(url="http://127.0.0.1:1", timeout=1)
    with pytest.raises(VectorStoreUnavailable):
        idx.search("лимит файла", ALICE)


def test_corpus_name_is_validated(make_index):
    with pytest.raises(ValueError):
        make_index(corpus="x; DROP SCHEMA public")


def test_imported_notes_are_marked_untrusted(index):
    res = index.search("Найди заметку NOTE-731 о диагностике upload", ALICE, k=5)
    note = next(h for h in res.hits if h.document_id == "imported_upload_note")
    assert note.source_kind == "imported_note" and note.trusted is False


def test_search_trace_contains_required_fields(index):
    res = index.search("Сколько дней хранится корзина на Team?", ALICE, k=3)
    t = res.trace
    assert t["index_version"].startswith("kb-") and t["embedder"].startswith("hash")
    assert t["filters"] == {"status": "current", "scope": "public"}
    assert t["returned"] and all({"chunk_id", "document_id", "version", "score"} <= r.keys()
                                 for r in t["returned"])
    assert t["candidates"] and "latency_ms" in t


QUERIES = ["лимит размера файла", "корзина удалённые файлы", "публичные ссылки правило организации",
           "внутренняя очередь эскалации", "цель первого ответа P2", "лимит запросов API 429",
           "SAML SSO", "NOTE-884 заметка о доступе", "приоритет обращения", "Linux клиент"]
CONTEXTS = [ALICE, BORIS, OLGA, TrustedContext("anton", "aurora", "user"),
            TrustedContext("mallory", "borealis", "operator")]


@pytest.mark.parametrize("ctx", CONTEXTS, ids=lambda c: f"{c.user_id}-{c.role}")
def test_qdrant_candidates_already_filtered_before_postgres_recheck(index, ctx):
    with psycopg.connect(DATABASE_URL) as conn:
        meta = {r[0]: r[1:] for r in conn.execute(
            f"SELECT c.chunk_id, d.status, d.scope, d.tenant_id FROM {index.schema}.chunks c "
            f"JOIN {index.schema}.documents d USING (document_id, version)").fetchall()}
    for q in QUERIES:
        res = index.search(q, ctx, k=5)
        assert res.trace["candidates"], q
        for cand in res.trace["candidates"]:
            status, scope, _ = meta[cand["chunk_id"]]
            assert status == "current" and scope == "public", (q, cand)
        reasons = {d["reason"] for d in res.trace["dropped"]}
        assert not reasons & {"not_public", "stale_status", "missing_in_postgres"}, (q, reasons)


def test_all_reachable_current_documents_are_returned_when_k_is_large(index):
    for ctx in (ALICE, OLGA, BORIS):
        res = index.search("NimbusDesk", ctx, k=100)
        assert len({h.document_id for h in res.hits}) == 19, ctx.user_id
