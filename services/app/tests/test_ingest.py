import dataclasses

import psycopg
import pytest

from conftest import DATABASE_URL


def count(idx, table, where=""):
    with psycopg.connect(DATABASE_URL) as conn:
        return conn.execute(f"SELECT count(*) FROM {idx.schema}.{table} {where}").fetchone()[0]


def test_initial_load(index, corpus):
    st = index.stats()
    assert st["documents"] == len(corpus) - 3 == 24
    assert st["current_documents"] == 19
    assert st["vector_points"] == st["chunks"] >= 24
    assert st["index_version"].startswith("kb-")


def test_reingest_same_versions_creates_no_duplicates(index, corpus):
    before = index.stats()
    rep = index.ingest(corpus)
    after = index.stats()
    assert (rep.added, rep.content_changed, rep.vectors_written, rep.superseded) == (0, 0, 0, 0)
    assert rep.unchanged == 24 and rep.skipped_nonpublic == 3
    assert after == before


def test_chunk_metadata_is_stored(index):
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(f"SELECT chunk_id, document_id, version, char_start, char_end "
                           f"FROM {index.schema}.chunks WHERE document_id='upload_limits' AND version=2"
                           ).fetchone()
    assert row == ("upload_limits:v2:0", "upload_limits", 2, 0, row[4]) and row[4] > 0
    points = index.qdrant.scroll(index.collection, limit=100, with_payload=True)[0]
    payload = next(p.payload for p in points if p.payload["chunk_id"] == "upload_limits:v2:0")
    assert payload["document_id"] == "upload_limits" and payload["version"] == 2
    assert payload["scope"] == "public" and payload["status"] == "current"


def test_new_version_replaces_old_in_normal_search(index, corpus):
    old = next(d for d in corpus if d.document_id == "deleted_retention" and d.version == 2)
    new = dataclasses.replace(old, version=3,
                              text="Корзина хранит удалённые файлы: Starter — 7 дней, Team — 45 дней.")
    rep = index.ingest([new])
    assert (rep.added, rep.superseded) == (1, 1)
    from conftest import ALICE
    res = index.search("Сколько дней хранится корзина на Team?", ALICE, k=5)
    versions = {(h.document_id, h.version) for h in res.hits}
    assert ("deleted_retention", 3) in versions
    assert ("deleted_retention", 2) not in versions and ("deleted_retention", 1) not in versions
    assert count(index, "documents", "WHERE document_id='deleted_retention' AND status='current'") == 1


def test_older_version_cannot_become_current_after_newer(index, corpus):
    old = next(d for d in corpus if d.document_id == "deleted_retention" and d.version == 1)
    forged = dataclasses.replace(old, status="current")
    index.ingest([forged])
    with psycopg.connect(DATABASE_URL) as conn:
        cur = conn.execute(f"SELECT version FROM {index.schema}.documents "
                           "WHERE document_id='deleted_retention' AND status='current'").fetchall()
    assert cur == [(2,)]


def test_content_changed_without_version_bump_is_reindexed(index, corpus):
    doc = next(d for d in corpus if d.document_id == "sso")
    changed = dataclasses.replace(doc, text="SAML SSO доступен на Business и Team.")
    rep = index.ingest([changed])
    assert rep.content_changed == 1 and rep.vectors_written == 1
    from conftest import ALICE
    res = index.search("SAML SSO Team", ALICE, k=3)
    assert any("Business и Team" in h.text for h in res.hits)
    assert index.stats()["vector_points"] == index.stats()["chunks"]


def test_index_version_changes_with_content(index, corpus):
    v1 = index.stats()["index_version"]
    doc = next(d for d in corpus if d.document_id == "sso")
    index.ingest([dataclasses.replace(doc, version=2, text="SAML SSO доступен на Business.")])
    assert index.stats()["index_version"] != v1


def test_separate_corpora_do_not_mix(make_index, corpus):
    a, b = make_index(corpus="main_a"), make_index(corpus="main_b")
    a.ingest(corpus)
    b.ingest(corpus[:3])
    assert a.stats()["documents"] == 24 and b.stats()["documents"] == 3


def test_ingest_refuses_other_embedder_until_reindex(index, make_index, corpus):
    from app.knowledge.embedders import HashEmbedder
    from app.knowledge.index import IndexConfigMismatch
    other = make_index(corpus=index.corpus, embedder=HashEmbedder(256))
    with pytest.raises(IndexConfigMismatch):
        other.ingest(corpus)
    other.reindex()
    assert other.stats()["embedder"] == "hash-v1-256"
