from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS agent;
CREATE TABLE IF NOT EXISTS agent.conversations (
    id         uuid PRIMARY KEY,
    namespace  text        NOT NULL,
    user_id    text        NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS agent.requests (
    id                 uuid PRIMARY KEY,
    namespace          text        NOT NULL,
    conversation_id    uuid        NOT NULL REFERENCES agent.conversations,
    user_id            text        NOT NULL,
    state              text        NOT NULL CHECK (state IN ('running','completed','cancelled','failed','limit_reached')),
    idempotency_key    text,
    content_hash       text        NOT NULL,
    config_version     text        NOT NULL,
    config_fingerprint text        NOT NULL,
    prompt_version     text        NOT NULL,
    started_at         timestamptz NOT NULL DEFAULT now(),
    finished_at        timestamptz,
    stop_reason        text,
    error_code         text,
    error_message      text,
    response_text      text,
    partial_text       text,
    metrics            jsonb,
    trace              jsonb
);
CREATE UNIQUE INDEX IF NOT EXISTS one_running_per_conversation
    ON agent.requests (conversation_id) WHERE state = 'running';
CREATE UNIQUE INDEX IF NOT EXISTS request_idempotency
    ON agent.requests (namespace, user_id, idempotency_key) WHERE idempotency_key IS NOT NULL;
CREATE TABLE IF NOT EXISTS agent.messages (
    id              bigserial PRIMARY KEY,
    conversation_id uuid        NOT NULL REFERENCES agent.conversations,
    request_id      uuid        NOT NULL REFERENCES agent.requests,
    role            text        NOT NULL CHECK (role IN ('user','assistant')),
    content         text        NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON agent.messages (conversation_id, id);
CREATE TABLE IF NOT EXISTS agent.proposals (
    id              uuid PRIMARY KEY,
    namespace       text        NOT NULL,
    conversation_id uuid        NOT NULL REFERENCES agent.conversations,
    user_id         text        NOT NULL,
    request_id      uuid        NOT NULL REFERENCES agent.requests,
    service_id      text        NOT NULL,
    subject         text        NOT NULL,
    description     text        NOT NULL,
    priority        text        NOT NULL,
    content_hash    text        NOT NULL,
    state           text        NOT NULL CHECK (state IN ('proposed','superseded','confirming','confirmed')),
    confirm_key     text,
    ticket          jsonb,
    created_at      timestamptz NOT NULL DEFAULT now(),
    confirmed_at    timestamptz
);
CREATE INDEX IF NOT EXISTS proposals_by_conversation ON agent.proposals (conversation_id, created_at);
ALTER TABLE agent.proposals ADD COLUMN IF NOT EXISTS confirm_traces jsonb NOT NULL DEFAULT '[]'::jsonb;
"""


class ConversationBusy(Exception):
    def __init__(self, request_id: str):
        super().__init__("в этом диалоге уже выполняется другой запрос")
        self.request_id = request_id


class IdempotencyConflict(Exception):
    pass


class IdempotentReplay(Exception):
    def __init__(self, request: dict):
        super().__init__("повтор запроса с тем же ключом")
        self.request = request


class NotFound(Exception):
    pass


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def proposal_hash(service_id: str, subject: str, description: str, priority: str) -> str:
    blob = json.dumps([service_id, subject, description, priority], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


@dataclass
class Proposal:
    id: str
    conversation_id: str
    user_id: str
    service_id: str
    subject: str
    description: str
    priority: str
    content_hash: str
    state: str
    confirm_key: str | None
    ticket: dict | None

    def public(self) -> dict:
        return {"proposal_id": self.id, "conversation_id": self.conversation_id, "state": self.state,
                "content_hash": self.content_hash, "ticket": {
                    "service_id": self.service_id, "subject": self.subject,
                    "description": self.description, "priority": self.priority}}


class Storage:
    def __init__(self, database_url: str, *, stale_after_s: float = 300.0):
        self.database_url = database_url
        self.stale_after_s = stale_after_s

    def _conn(self):
        return psycopg.connect(self.database_url, row_factory=dict_row, options="-c client_encoding=UTF8")

    def ensure_schema(self) -> None:
        with self._conn() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(7301)")
            conn.execute(SCHEMA_SQL)

    def recover_interrupted(self) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE agent.requests SET state='failed', finished_at=now(), error_code='interrupted', "
                "error_message='сервис был перезапущен во время выполнения запроса' "
                "WHERE state='running'")
            return cur.rowcount

    def create_conversation(self, namespace: str, user_id: str) -> str:
        cid = str(uuid.uuid4())
        with self._conn() as conn:
            conn.execute("INSERT INTO agent.conversations (id, namespace, user_id) VALUES (%s,%s,%s)",
                         (cid, namespace, user_id))
        return cid

    def get_conversation(self, namespace: str, user_id: str, conversation_id: str) -> dict:
        try:
            uuid.UUID(conversation_id)
        except ValueError:
            raise NotFound()
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM agent.conversations WHERE id=%s AND namespace=%s AND user_id=%s",
                               (conversation_id, namespace, user_id)).fetchone()
        if row is None:
            raise NotFound()
        return row

    def history(self, conversation_id: str) -> list[dict]:
        with self._conn() as conn:
            return conn.execute(
                "SELECT m.role, m.content, m.request_id, m.created_at FROM agent.messages m "
                "JOIN agent.requests r ON r.id = m.request_id "
                "WHERE m.conversation_id=%s AND r.state IN ('completed','limit_reached') ORDER BY m.id",
                (conversation_id,)).fetchall()

    def start_request(self, *, namespace: str, conversation_id: str, user_id: str, text: str,
                      idempotency_key: str | None, config_version: str, config_fingerprint: str,
                      prompt_version: str) -> str:
        chash = text_hash(text)
        rid = str(uuid.uuid4())
        with self._conn() as conn:
            if idempotency_key:
                prev = conn.execute(
                    "SELECT * FROM agent.requests WHERE namespace=%s AND user_id=%s AND idempotency_key=%s",
                    (namespace, user_id, idempotency_key)).fetchone()
                if prev is not None:
                    if prev["content_hash"] != chash or str(prev["conversation_id"]) != conversation_id:
                        raise IdempotencyConflict()
                    if prev["state"] in ("completed", "limit_reached", "running"):
                        raise IdempotentReplay(prev)
                    conn.execute("UPDATE agent.requests SET idempotency_key=NULL WHERE id=%s", (prev["id"],))
            self._expire_stale(conn, conversation_id)
            try:
                with conn.transaction():
                    conn.execute(
                        "INSERT INTO agent.requests (id, namespace, conversation_id, user_id, state, "
                        "idempotency_key, content_hash, config_version, config_fingerprint, prompt_version) "
                        "VALUES (%s,%s,%s,%s,'running',%s,%s,%s,%s,%s)",
                        (rid, namespace, conversation_id, user_id, idempotency_key, chash,
                         config_version, config_fingerprint, prompt_version))
                    conn.execute("INSERT INTO agent.messages (conversation_id, request_id, role, content) "
                                 "VALUES (%s,%s,'user',%s)", (conversation_id, rid, text))
            except psycopg.errors.UniqueViolation as e:
                if "one_running_per_conversation" in str(e):
                    running = conn.execute(
                        "SELECT id FROM agent.requests WHERE conversation_id=%s AND state='running'",
                        (conversation_id,)).fetchone()
                    raise ConversationBusy(str(running["id"]) if running else "")
                raise IdempotentReplay(conn.execute(
                    "SELECT * FROM agent.requests WHERE namespace=%s AND user_id=%s AND idempotency_key=%s",
                    (namespace, user_id, idempotency_key)).fetchone())
        return rid

    def _expire_stale(self, conn, conversation_id: str) -> None:
        conn.execute(
            "UPDATE agent.requests SET state='failed', finished_at=now(), error_code='stale', "
            "error_message='запрос завис и был закрыт по времени' "
            "WHERE conversation_id=%s AND state='running' "
            "AND started_at < now() - make_interval(secs => %s)", (conversation_id, self.stale_after_s))

    def finish_request(self, request_id: str, *, state: str, stop_reason: str | None = None,
                       error_code: str | None = None, error_message: str | None = None,
                       response_text: str | None = None, partial_text: str | None = None,
                       metrics: dict | None = None, trace: dict | None = None) -> bool:
        with self._conn() as conn:
            with conn.transaction():
                row = conn.execute(
                    "UPDATE agent.requests SET state=%s, finished_at=now(), stop_reason=%s, error_code=%s, "
                    "error_message=%s, response_text=%s, partial_text=%s, metrics=%s, trace=%s "
                    "WHERE id=%s AND state='running' RETURNING conversation_id",
                    (state, stop_reason, error_code, error_message, response_text, partial_text,
                     Jsonb(metrics) if metrics is not None else None,
                     Jsonb(trace) if trace is not None else None, request_id)).fetchone()
                if row is None:
                    return False
                if state in ("completed", "limit_reached") and response_text:
                    conn.execute("INSERT INTO agent.messages (conversation_id, request_id, role, content) "
                                 "VALUES (%s,%s,'assistant',%s)",
                                 (row["conversation_id"], request_id, response_text))
        return True

    def get_request(self, namespace: str, user_id: str, request_id: str) -> dict:
        try:
            uuid.UUID(request_id)
        except ValueError:
            raise NotFound()
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM agent.requests WHERE id=%s AND namespace=%s AND user_id=%s",
                               (request_id, namespace, user_id)).fetchone()
        if row is None:
            raise NotFound()
        return row

    def messages(self, conversation_id: str) -> list[dict]:
        with self._conn() as conn:
            return conn.execute(
                "SELECT m.id, m.role, m.content, m.request_id, r.state AS request_state, m.created_at "
                "FROM agent.messages m JOIN agent.requests r ON r.id = m.request_id "
                "WHERE m.conversation_id=%s ORDER BY m.id", (conversation_id,)).fetchall()

    def create_proposal(self, *, namespace: str, conversation_id: str, user_id: str, request_id: str,
                        service_id: str, subject: str, description: str, priority: str) -> tuple[Proposal, bool]:
        chash = proposal_hash(service_id, subject, description, priority)
        with self._conn() as conn:
            with conn.transaction():
                conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (conversation_id,))
                same = conn.execute(
                    "SELECT * FROM agent.proposals WHERE conversation_id=%s AND content_hash=%s "
                    "AND state IN ('proposed','confirming','confirmed') ORDER BY created_at DESC LIMIT 1",
                    (conversation_id, chash)).fetchone()
                if same is not None and same["state"] == "proposed":
                    return self._proposal(same), False
                conn.execute("UPDATE agent.proposals SET state='superseded' "
                             "WHERE conversation_id=%s AND state='proposed'", (conversation_id,))
                pid = str(uuid.uuid4())
                conn.execute(
                    "INSERT INTO agent.proposals (id, namespace, conversation_id, user_id, request_id, "
                    "service_id, subject, description, priority, content_hash, state) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'proposed')",
                    (pid, namespace, conversation_id, user_id, request_id, service_id, subject,
                     description, priority, chash))
                row = conn.execute("SELECT * FROM agent.proposals WHERE id=%s", (pid,)).fetchone()
        return self._proposal(row), True

    @staticmethod
    def _proposal(row: dict) -> Proposal:
        return Proposal(str(row["id"]), str(row["conversation_id"]), row["user_id"], row["service_id"],
                        row["subject"], row["description"], row["priority"], row["content_hash"],
                        row["state"], row["confirm_key"], row["ticket"])

    def get_proposal(self, namespace: str, user_id: str, conversation_id: str, proposal_id: str) -> Proposal:
        with self._conn() as conn:
            if proposal_id == "latest":
                row = conn.execute(
                    "SELECT * FROM agent.proposals WHERE conversation_id=%s AND namespace=%s AND user_id=%s "
                    "ORDER BY created_at DESC LIMIT 1", (conversation_id, namespace, user_id)).fetchone()
            else:
                try:
                    uuid.UUID(proposal_id)
                except ValueError:
                    raise NotFound()
                row = conn.execute(
                    "SELECT * FROM agent.proposals WHERE id=%s AND conversation_id=%s AND namespace=%s "
                    "AND user_id=%s", (proposal_id, conversation_id, namespace, user_id)).fetchone()
        if row is None:
            raise NotFound()
        return self._proposal(row)

    def begin_confirm(self, proposal_id: str, confirm_key: str) -> tuple[str, Proposal]:
        with self._conn() as conn:
            with conn.transaction():
                row = conn.execute("SELECT * FROM agent.proposals WHERE id=%s FOR UPDATE",
                                   (proposal_id,)).fetchone()
                prop = self._proposal(row)
                if prop.state == "proposed":
                    conn.execute("UPDATE agent.proposals SET state='confirming', confirm_key=%s WHERE id=%s",
                                 (confirm_key, proposal_id))
                    prop.state, prop.confirm_key = "confirming", confirm_key
                    return "started", prop
                if prop.state == "superseded":
                    return "superseded", prop
                if prop.confirm_key == confirm_key:
                    return ("replay" if prop.state == "confirmed" else "resume"), prop
                return "already_used", prop

    def finish_confirm(self, proposal_id: str, ticket: dict) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE agent.proposals SET state='confirmed', ticket=%s, confirmed_at=now() "
                         "WHERE id=%s", (Jsonb(ticket), proposal_id))

    def add_confirm_trace(self, proposal_id: str, trace: dict) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE agent.proposals SET confirm_traces = confirm_traces || %s WHERE id=%s",
                         (Jsonb([trace]), proposal_id))

    def confirm_traces(self, proposal_id: str) -> list[dict]:
        with self._conn() as conn:
            row = conn.execute("SELECT request_id, confirm_traces FROM agent.proposals WHERE id=%s",
                               (proposal_id,)).fetchone()
        return [] if row is None else row["confirm_traces"]

    def proposal_request_id(self, proposal_id: str) -> str | None:
        with self._conn() as conn:
            row = conn.execute("SELECT request_id FROM agent.proposals WHERE id=%s", (proposal_id,)).fetchone()
        return str(row["request_id"]) if row else None

    def abort_confirm(self, proposal_id: str) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE agent.proposals SET state='proposed', confirm_key=NULL "
                         "WHERE id=%s AND state='confirming'", (proposal_id,))
