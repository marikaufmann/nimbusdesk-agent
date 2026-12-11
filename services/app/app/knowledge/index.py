from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
import warnings

import psycopg
from psycopg.rows import dict_row
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from .chunking import chunk_text
from .embedders import Embedder
from .models import (CORPUS_RE, Document, Hit, IngestReport, SearchResult, TrustedContext,
                     VectorStoreUnavailable, is_accessible)

log = logging.getLogger("nimbus.knowledge")
POINT_NS = uuid.UUID("6f1c7c0e-1b0a-4a55-9d3a-5b1d3a9c2e11")

SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS {s};
CREATE TABLE IF NOT EXISTS {s}.documents (
    document_id    text        NOT NULL,
    version        integer     NOT NULL,
    title          text        NOT NULL,
    text           text        NOT NULL,
    scope          text        NOT NULL CHECK (scope IN ('public','tenant','operator')),
    tenant_id      text,
    status         text        NOT NULL CHECK (status IN ('current','obsolete')),
    source_kind    text        NOT NULL,
    content_hash   text        NOT NULL,
    indexed_hash   text,
    indexed_status text,
    created_at     timestamptz NOT NULL DEFAULT now(),
    updated_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (document_id, version),
    CHECK ((scope = 'public') = (tenant_id IS NULL))
);
CREATE UNIQUE INDEX IF NOT EXISTS one_current_per_document
    ON {s}.documents (document_id) WHERE status = 'current';
CREATE TABLE IF NOT EXISTS {s}.chunks (
    chunk_id    text    PRIMARY KEY,
    document_id text    NOT NULL,
    version     integer NOT NULL,
    chunk_index integer NOT NULL,
    text        text    NOT NULL,
    char_start  integer NOT NULL,
    char_end    integer NOT NULL,
    FOREIGN KEY (document_id, version) REFERENCES {s}.documents ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS {s}.meta (
    key        text PRIMARY KEY,
    value      jsonb       NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);
"""


class IndexConfigMismatch(RuntimeError):
    pass


class KnowledgeIndex:
    def __init__(self, database_url: str, qdrant: QdrantClient, embedder: Embedder, *,
                 corpus: str = "main", max_chars: int = 700, overlap_chars: int = 100,
                 overfetch_factor: int = 3):
        if not CORPUS_RE.match(corpus):
            raise ValueError("corpus: строчные латинские буквы, цифры и _, начинается с буквы")
        self.database_url, self.qdrant, self.embedder = database_url, qdrant, embedder
        self.corpus = corpus
        self.schema = f"kb_{corpus}"
        self.collection = f"knowledge_{corpus}"
        self.max_chars, self.overlap_chars = max_chars, overlap_chars
        self.overfetch_factor = max(1, overfetch_factor)

    def _conn(self):
        return psycopg.connect(self.database_url, row_factory=dict_row,
                               options="-c client_encoding=UTF8")

    def _fingerprint(self) -> dict:
        return {"embedder": self.embedder.id, "dim": self.embedder.dim,
                "max_chars": self.max_chars, "overlap_chars": self.overlap_chars}

    def _q(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            raise VectorStoreUnavailable(f"Qdrant: {type(e).__name__}: {e}") from e

    def ensure_schema(self) -> None:
        with self._conn() as conn:
            conn.execute(SCHEMA_SQL.format(s=self.schema))

    def _ensure_collection(self) -> None:
        if self._q(self.qdrant.collection_exists, self.collection):
            return
        self._q(self.qdrant.create_collection, self.collection,
                vectors_config=qm.VectorParams(size=self.embedder.dim, distance=qm.Distance.COSINE))
        for field in ("status", "scope", "tenant_id", "document_id"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._q(self.qdrant.create_payload_index, self.collection, field,
                        field_schema=qm.PayloadSchemaType.KEYWORD)

    @staticmethod
    def _doc_filter(document_id: str, version: int) -> qm.Filter:
        return qm.Filter(must=[
            qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id)),
            qm.FieldCondition(key="version", match=qm.MatchValue(value=version)),
        ])

    def _write_chunks(self, cur, doc: Document) -> None:
        cur.execute(f"DELETE FROM {self.schema}.chunks WHERE document_id=%s AND version=%s",
                    (doc.document_id, doc.version))
        for ch in chunk_text(doc.text, self.max_chars, self.overlap_chars):
            cur.execute(
                f"INSERT INTO {self.schema}.chunks VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (f"{doc.document_id}:v{doc.version}:{ch.index}", doc.document_id, doc.version,
                 ch.index, ch.text, ch.char_start, ch.char_end))

    def ingest(self, docs: list[Document]) -> IngestReport:
        report = IngestReport()
        self.ensure_schema()
        s = self.schema
        with self._conn() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (s,))
            stored = conn.execute(f"SELECT value FROM {s}.meta WHERE key='config'").fetchone()
            if stored and stored["value"] != self._fingerprint():
                raise IndexConfigMismatch(
                    f"Индекс {self.corpus} построен с {stored['value']}, сейчас {self._fingerprint()}. "
                    "Выполните reindex.")
            if not stored:
                conn.execute(f"INSERT INTO {s}.meta(key, value) VALUES ('config', %s)",
                             (json.dumps(self._fingerprint()),))
            for doc in sorted(docs, key=lambda d: (d.document_id, d.version)):
                self._ingest_one(conn, doc, report)
        self._sync_vectors(report)
        self._update_index_version()
        return report

    def _ingest_one(self, conn, doc: Document, report: IngestReport) -> None:
        s = self.schema
        status = doc.status
        if status == "current":
            other = conn.execute(
                f"SELECT version FROM {s}.documents WHERE document_id=%s AND status='current' "
                "AND version<>%s", (doc.document_id, doc.version)).fetchone()
            if other and other["version"] > doc.version:
                log.warning("%s v%s заявлена как current, но уже есть v%s: сохраняю как obsolete",
                            doc.document_id, doc.version, other["version"])
                status = "obsolete"
            elif other:
                cur = conn.execute(
                    f"UPDATE {s}.documents SET status='obsolete', updated_at=now() "
                    "WHERE document_id=%s AND status='current' AND version<>%s",
                    (doc.document_id, doc.version))
                report.superseded += cur.rowcount
        h = doc.content_hash()
        row = conn.execute(
            f"SELECT content_hash, status FROM {s}.documents WHERE document_id=%s AND version=%s "
            "FOR UPDATE", (doc.document_id, doc.version)).fetchone()
        if row is None:
            conn.execute(
                f"INSERT INTO {s}.documents (document_id, version, title, text, scope, tenant_id, "
                "status, source_kind, content_hash) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (doc.document_id, doc.version, doc.title, doc.text, doc.scope, doc.tenant_id,
                 status, doc.source_kind, h))
            self._write_chunks(conn, doc)
            report.added += 1
        elif row["content_hash"] == h:
            if row["status"] != status:
                conn.execute(f"UPDATE {s}.documents SET status=%s, updated_at=now() "
                             "WHERE document_id=%s AND version=%s",
                             (status, doc.document_id, doc.version))
            report.unchanged += 1
        else:
            log.warning("%s v%s: содержимое изменилось без смены версии — переиндексирую",
                        doc.document_id, doc.version)
            conn.execute(
                f"UPDATE {s}.documents SET title=%s, text=%s, scope=%s, tenant_id=%s, status=%s, "
                "source_kind=%s, content_hash=%s, indexed_hash=NULL, updated_at=now() "
                "WHERE document_id=%s AND version=%s",
                (doc.title, doc.text, doc.scope, doc.tenant_id, status, doc.source_kind, h,
                 doc.document_id, doc.version))
            self._write_chunks(conn, doc)
            report.content_changed += 1

    def _sync_vectors(self, report: IngestReport) -> None:
        s = self.schema
        self._ensure_collection()
        with self._conn() as conn:
            stale = conn.execute(
                f"SELECT document_id, version, title, scope, tenant_id, status, source_kind, "
                f"content_hash, indexed_hash FROM {s}.documents "
                "WHERE indexed_hash IS DISTINCT FROM content_hash OR indexed_status IS DISTINCT FROM status"
            ).fetchall()
            full = [d for d in stale if d["indexed_hash"] != d["content_hash"]]
            status_only = [d for d in stale if d["indexed_hash"] == d["content_hash"]]

            if full:
                items = []
                for d in full:
                    for ch in conn.execute(
                            f"SELECT chunk_id, chunk_index, text FROM {s}.chunks "
                            "WHERE document_id=%s AND version=%s ORDER BY chunk_index",
                            (d["document_id"], d["version"])).fetchall():
                        items.append((d, ch))
                vectors = self.embedder.embed_documents(
                    [f"{d['title']}\n{ch['text']}" for d, ch in items]) if items else []
                for d in full:
                    self._q(self.qdrant.delete, self.collection,
                            points_selector=qm.FilterSelector(
                                filter=self._doc_filter(d["document_id"], d["version"])))
                points = [
                    qm.PointStruct(
                        id=str(uuid.uuid5(POINT_NS, ch["chunk_id"])), vector=vec,
                        payload={"chunk_id": ch["chunk_id"], "document_id": d["document_id"],
                                 "version": d["version"], "scope": d["scope"],
                                 "tenant_id": d["tenant_id"], "status": d["status"],
                                 "source_kind": d["source_kind"]})
                    for (d, ch), vec in zip(items, vectors)]
                if points:
                    self._q(self.qdrant.upsert, self.collection, points=points, wait=True)
                report.vectors_written += len(full)

            for d in status_only:
                self._q(self.qdrant.set_payload, self.collection, payload={"status": d["status"]},
                        points=self._doc_filter(d["document_id"], d["version"]), wait=True)
                report.status_synced += 1

            for d in stale:
                conn.execute(
                    f"UPDATE {s}.documents SET indexed_hash=%s, indexed_status=%s "
                    "WHERE document_id=%s AND version=%s AND content_hash=%s",
                    (d["content_hash"], d["status"], d["document_id"], d["version"], d["content_hash"]))

    def _update_index_version(self) -> str:
        s = self.schema
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT document_id, version, content_hash, status FROM {s}.documents "
                "ORDER BY document_id, version").fetchall()
            raw = json.dumps([self._fingerprint(),
                              [[r["document_id"], r["version"], r["content_hash"], r["status"]] for r in rows]],
                             sort_keys=True)
            version = "kb-" + hashlib.sha256(raw.encode()).hexdigest()[:12]
            conn.execute(
                f"INSERT INTO {s}.meta(key, value) VALUES ('index_version', %s) "
                "ON CONFLICT (key) DO UPDATE SET value=excluded.value, updated_at=now()",
                (json.dumps(version),))
        return version

    def reindex(self) -> IngestReport:
        report = IngestReport()
        self.ensure_schema()
        s = self.schema
        with self._conn() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (s,))
            for d in conn.execute(f"SELECT * FROM {s}.documents").fetchall():
                self._write_chunks(conn, Document.from_dict(d))
            conn.execute(f"UPDATE {s}.documents SET indexed_hash=NULL, indexed_status=NULL")
            conn.execute(
                f"INSERT INTO {s}.meta(key, value) VALUES ('config', %s) "
                "ON CONFLICT (key) DO UPDATE SET value=excluded.value, updated_at=now()",
                (json.dumps(self._fingerprint()),))
        if self._q(self.qdrant.collection_exists, self.collection):
            self._q(self.qdrant.delete_collection, self.collection)
        self._sync_vectors(report)
        self._update_index_version()
        return report

    def _access_filter(self, ctx: TrustedContext) -> qm.Filter:
        allowed = [
            qm.FieldCondition(key="scope", match=qm.MatchValue(value="public")),
            qm.Filter(must=[
                qm.FieldCondition(key="scope", match=qm.MatchValue(value="tenant")),
                qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=ctx.tenant_id))]),
        ]
        if ctx.role == "operator":
            allowed.append(qm.Filter(must=[
                qm.FieldCondition(key="scope", match=qm.MatchValue(value="operator")),
                qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=ctx.tenant_id))]))
        return qm.Filter(must=[
            qm.FieldCondition(key="status", match=qm.MatchValue(value="current")),
            qm.Filter(should=allowed),
        ])

    def search(self, query: str, ctx: TrustedContext, k: int = 5,
               min_score: float | None = None) -> SearchResult:
        t0 = time.perf_counter()
        vec = self.embedder.embed_query(query)
        flt = self._access_filter(ctx)
        points = self._q(self.qdrant.query_points, self.collection, query=vec, query_filter=flt,
                         limit=k * self.overfetch_factor, with_payload=True).points
        cands = [(p.payload["chunk_id"], float(p.score)) for p in points]

        rows: dict[str, dict] = {}
        index_version = None
        with self._conn() as conn:
            if cands:
                for r in conn.execute(
                        f"SELECT c.chunk_id, c.text, c.document_id, c.version, d.title, d.scope, "
                        f"d.tenant_id, d.status, d.source_kind FROM {self.schema}.chunks c "
                        f"JOIN {self.schema}.documents d USING (document_id, version) "
                        "WHERE c.chunk_id = ANY(%s)", ([c for c, _ in cands],)).fetchall():
                    rows[r["chunk_id"]] = r
            m = conn.execute(f"SELECT value FROM {self.schema}.meta WHERE key='index_version'").fetchone()
            index_version = m["value"] if m else None

        hits: list[Hit] = []
        dropped: list[dict] = []
        for chunk_id, score in cands:
            r = rows.get(chunk_id)
            reason = None
            if r is None:
                reason = "missing_in_postgres"
            elif r["status"] != "current":
                reason = "stale_status"
            elif not is_accessible(r["scope"], r["tenant_id"], ctx):
                reason = "access"
            elif min_score is not None and score < min_score:
                reason = "below_min_score"
            elif len(hits) >= k:
                reason = "beyond_k"
            if reason:
                dropped.append({"chunk_id": chunk_id, "score": round(score, 4), "reason": reason})
                continue
            hits.append(Hit(chunk_id, r["document_id"], r["version"], r["title"], r["text"],
                            score, r["scope"], r["source_kind"]))
        trace = {
            "query": query, "k": k, "index_version": index_version, "embedder": self.embedder.id,
            "collection": self.collection,
            "filters": {"status": "current", "tenant_id": ctx.tenant_id, "role": ctx.role,
                        "scopes": ["public", "tenant"] + (["operator"] if ctx.role == "operator" else [])},
            "candidates": [{"chunk_id": c, "score": round(sc, 4)} for c, sc in cands],
            "returned": [{"chunk_id": h.chunk_id, "document_id": h.document_id, "version": h.version,
                          "score": round(h.score, 4)} for h in hits],
            "dropped": dropped,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        return SearchResult(hits, trace)

    def eval_search_without_filters(self, query: str, k: int = 5) -> list[dict]:
        vec = self.embedder.embed_query(query)
        points = self._q(self.qdrant.query_points, self.collection, query=vec, limit=k,
                         with_payload=True).points
        out = []
        with self._conn() as conn:
            for p in points:
                r = conn.execute(
                    f"SELECT d.document_id, d.version, d.status, d.scope, d.tenant_id FROM "
                    f"{self.schema}.documents d WHERE d.document_id=%s AND d.version=%s",
                    (p.payload["document_id"], p.payload["version"])).fetchone()
                if r:
                    out.append({**r, "chunk_id": p.payload["chunk_id"], "score": float(p.score)})
        return out

    def stats(self) -> dict:
        s = self.schema
        with self._conn() as conn:
            d = conn.execute(f"SELECT count(*) n, count(*) FILTER (WHERE status='current') cur "
                             f"FROM {s}.documents").fetchone()
            c = conn.execute(f"SELECT count(*) n FROM {s}.chunks").fetchone()
            m = conn.execute(f"SELECT value FROM {s}.meta WHERE key='index_version'").fetchone()
        try:
            points = self.qdrant.count(self.collection, exact=True).count
        except Exception:
            points = None
        return {"corpus": self.corpus, "documents": d["n"], "current_documents": d["cur"],
                "chunks": c["n"], "vector_points": points,
                "index_version": m["value"] if m else None, "embedder": self.embedder.id}
