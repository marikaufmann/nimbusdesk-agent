from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

SCOPES = ("public", "tenant", "operator")
STATUSES = ("current", "obsolete")
CORPUS_RE = re.compile(r"^[a-z][a-z0-9_]{0,40}$")


@dataclass(frozen=True)
class TrustedContext:
    user_id: str
    tenant_id: str
    role: str


@dataclass(frozen=True)
class Document:
    document_id: str
    version: int
    title: str
    text: str
    scope: str
    tenant_id: str | None
    status: str
    source_kind: str = "manual"

    def __post_init__(self):
        if self.scope not in SCOPES:
            raise ValueError(f"unknown scope {self.scope!r} in {self.document_id}")
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r} in {self.document_id}")
        if (self.scope == "public") != (self.tenant_id is None):
            raise ValueError(f"scope/tenant_id mismatch in {self.document_id}")
        if not self.text.strip() or not self.title.strip():
            raise ValueError(f"empty document {self.document_id}")

    @classmethod
    def from_dict(cls, d: dict) -> "Document":
        return cls(d["document_id"], int(d["version"]), d["title"], d["text"], d["scope"],
                   d.get("tenant_id"), d["status"], d.get("source_kind", "manual"))

    def content_hash(self) -> str:
        raw = "\x1f".join([self.title, self.text, self.scope, self.tenant_id or "", self.source_kind])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def is_accessible(scope: str, doc_tenant: str | None, ctx: TrustedContext) -> bool:
    if scope == "public":
        return True
    if scope == "tenant":
        return doc_tenant == ctx.tenant_id
    if scope == "operator":
        return doc_tenant == ctx.tenant_id and ctx.role == "operator"
    return False


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    document_id: str
    version: int
    title: str
    text: str
    score: float
    scope: str
    source_kind: str

    @property
    def trusted(self) -> bool:
        return self.source_kind == "manual"


@dataclass
class SearchResult:
    hits: list[Hit]
    trace: dict = field(default_factory=dict)


@dataclass
class IngestReport:
    added: int = 0
    unchanged: int = 0
    content_changed: int = 0
    superseded: int = 0
    vectors_written: int = 0
    status_synced: int = 0

    def __str__(self):
        return (f"added={self.added} unchanged={self.unchanged} content_changed={self.content_changed} "
                f"superseded={self.superseded} vectors_written={self.vectors_written} "
                f"status_synced={self.status_synced}")


class VectorStoreUnavailable(RuntimeError):
    pass
