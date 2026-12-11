from __future__ import annotations

import json
from pathlib import Path

from qdrant_client import QdrantClient

from ..settings import AgentConfig, database_url, qdrant_url
from .embedders import make_embedder
from .index import KnowledgeIndex
from .models import Document


def build_index(cfg: AgentConfig, *, qdrant: QdrantClient | None = None,
                db_url: str | None = None, corpus: str | None = None) -> KnowledgeIndex:
    r = cfg.retrieval
    emb = r["embedder"]
    return KnowledgeIndex(
        db_url or database_url(),
        qdrant or QdrantClient(url=qdrant_url(), timeout=10),
        make_embedder(emb["backend"], emb["model"], emb["dim"]),
        corpus=corpus or r.get("corpus", "main"),
        max_chars=r["chunking"]["max_chars"], overlap_chars=r["chunking"]["overlap_chars"],
        overfetch_factor=r.get("overfetch_factor", 3))


def read_documents(path: str | Path) -> list[Document]:
    return [Document.from_dict(json.loads(line))
            for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
