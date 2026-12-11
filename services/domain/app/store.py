from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

KNOWN_SERVICES = ("upload", "auth", "search")
PRIORITIES = ("P1", "P2", "P3")
FIRST_NEW_TICKET_NUMBER = 300

SCHEMA = """
CREATE TABLE IF NOT EXISTS namespaces (
    namespace TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS accounts (
    namespace TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    plan TEXT NOT NULL,
    region TEXT NOT NULL,
    storage_used_gib INTEGER NOT NULL,
    storage_limit_gib INTEGER NOT NULL,
    PRIMARY KEY (namespace, tenant_id)
);
CREATE TABLE IF NOT EXISTS statuses (
    namespace TEXT NOT NULL,
    service_id TEXT NOT NULL,
    region TEXT NOT NULL,
    status TEXT NOT NULL,
    incident_id TEXT,
    description TEXT NOT NULL,
    PRIMARY KEY (namespace, service_id, region)
);
CREATE TABLE IF NOT EXISTS tickets (
    namespace TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    service_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT,
    PRIMARY KEY (namespace, ticket_id)
);
CREATE TABLE IF NOT EXISTS idempotency (
    namespace TEXT NOT NULL,
    user_id TEXT NOT NULL,
    idem_key TEXT NOT NULL,
    body_hash TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    PRIMARY KEY (namespace, user_id, idem_key)
);
CREATE TABLE IF NOT EXISTS counters (
    namespace TEXT NOT NULL,
    name TEXT NOT NULL,
    value INTEGER NOT NULL,
    PRIMARY KEY (namespace, name)
);
CREATE TABLE IF NOT EXISTS faults (
    namespace TEXT NOT NULL,
    fault_type TEXT NOT NULL,
    remaining INTEGER NOT NULL,
    PRIMARY KEY (namespace, fault_type)
);
"""

TABLES_BY_NAMESPACE = (
    "accounts", "statuses", "tickets", "idempotency", "counters", "faults", "namespaces",
)


class IdempotencyConflict(Exception):
    pass


def body_hash(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _row(cursor_row) -> dict | None:
    return dict(cursor_row) if cursor_row is not None else None


class Store:
    def __init__(self, db_path: str, state_file: str):
        self._state = json.loads(Path(state_file).read_text(encoding="utf-8"))
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._lock = threading.RLock()
        self._conn.executescript(SCHEMA)
        self.identities = {i["user_id"]: i for i in self._state["identities"]}

    def _tx(self):
        return _Tx(self._conn, self._lock)

    def ensure_namespace(self, namespace: str) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT OR IGNORE INTO namespaces(namespace, created_at) VALUES (?, ?)",
                (namespace, _now()),
            )
            for a in self._state["accounts"]:
                c.execute(
                    "INSERT OR IGNORE INTO accounts VALUES (?,?,?,?,?,?,?)",
                    (namespace, a["tenant_id"], a["name"], a["plan"], a["region"],
                     a["storage_used_gib"], a["storage_limit_gib"]),
                )
            for s in self._state["service_statuses"]:
                c.execute(
                    "INSERT OR IGNORE INTO statuses VALUES (?,?,?,?,?,?)",
                    (namespace, s["service_id"], s["region"], s["status"],
                     s["incident_id"], s["description"]),
                )
            for t in self._state["tickets"]:
                c.execute(
                    "INSERT OR IGNORE INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (namespace, t["ticket_id"], t["user_id"], t["tenant_id"], t["service_id"],
                     t["subject"], t["description"], t["priority"], t["status"], None),
                )
            c.execute(
                "INSERT OR IGNORE INTO counters VALUES (?,?,?)",
                (namespace, "ticket", FIRST_NEW_TICKET_NUMBER - 1),
            )

    def reset_namespace(self, namespace: str) -> None:
        with self._tx() as c:
            for table in TABLES_BY_NAMESPACE:
                c.execute(f"DELETE FROM {table} WHERE namespace = ?", (namespace,))
        self.ensure_namespace(namespace)

    def get_account(self, namespace: str, tenant_id: str) -> dict | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT tenant_id, name, plan, region, storage_used_gib, storage_limit_gib "
                "FROM accounts WHERE namespace=? AND tenant_id=?", (namespace, tenant_id)
            ).fetchone()
        return _row(r)

    def get_status(self, namespace: str, service_id: str, region: str) -> dict | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT service_id, region, status, incident_id, description "
                "FROM statuses WHERE namespace=? AND service_id=? AND region=?",
                (namespace, service_id, region),
            ).fetchone()
        return _row(r)

    def get_ticket(self, namespace: str, ticket_id: str) -> dict | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT ticket_id, user_id, tenant_id, service_id, subject, description, "
                "priority, status, created_at FROM tickets WHERE namespace=? AND ticket_id=?",
                (namespace, ticket_id),
            ).fetchone()
        return _row(r)

    def list_tickets(self, namespace: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT ticket_id, user_id, tenant_id, service_id, subject, description, "
                "priority, status, created_at FROM tickets WHERE namespace=? ORDER BY ticket_id",
                (namespace,),
            ).fetchall()
        return [dict(r) for r in rows]

    def create_ticket(self, namespace: str, identity: dict, idem_key: str, payload: dict):
        h = body_hash(payload)
        with self._tx() as c:
            prev = c.execute(
                "SELECT body_hash, ticket_id FROM idempotency "
                "WHERE namespace=? AND user_id=? AND idem_key=?",
                (namespace, identity["user_id"], idem_key),
            ).fetchone()
            if prev is not None:
                if prev["body_hash"] != h:
                    raise IdempotencyConflict(idem_key)
                row = c.execute(
                    "SELECT ticket_id, user_id, tenant_id, service_id, subject, description, "
                    "priority, status, created_at FROM tickets WHERE namespace=? AND ticket_id=?",
                    (namespace, prev["ticket_id"]),
                ).fetchone()
                return dict(row), True
            number = c.execute(
                "SELECT value FROM counters WHERE namespace=? AND name='ticket'", (namespace,)
            ).fetchone()["value"] + 1
            c.execute(
                "UPDATE counters SET value=? WHERE namespace=? AND name='ticket'",
                (number, namespace),
            )
            ticket = {
                "ticket_id": f"T{number}",
                "user_id": identity["user_id"],
                "tenant_id": identity["tenant_id"],
                "service_id": payload["service_id"],
                "subject": payload["subject"],
                "description": payload["description"],
                "priority": payload["priority"],
                "status": "open",
                "created_at": _now(),
            }
            c.execute(
                "INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?)",
                (namespace, ticket["ticket_id"], ticket["user_id"], ticket["tenant_id"],
                 ticket["service_id"], ticket["subject"], ticket["description"],
                 ticket["priority"], ticket["status"], ticket["created_at"]),
            )
            c.execute(
                "INSERT INTO idempotency VALUES (?,?,?,?,?)",
                (namespace, identity["user_id"], idem_key, h, ticket["ticket_id"]),
            )
            return ticket, False

    def arm_fault(self, namespace: str, fault_type: str, count: int) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT INTO faults VALUES (?,?,?) ON CONFLICT(namespace, fault_type) "
                "DO UPDATE SET remaining=excluded.remaining",
                (namespace, fault_type, count),
            )

    def consume_fault(self, namespace: str, fault_type: str) -> bool:
        with self._tx() as c:
            r = c.execute(
                "SELECT remaining FROM faults WHERE namespace=? AND fault_type=?",
                (namespace, fault_type),
            ).fetchone()
            if r is None or r["remaining"] <= 0:
                return False
            c.execute(
                "UPDATE faults SET remaining=remaining-1 WHERE namespace=? AND fault_type=?",
                (namespace, fault_type),
            )
            return True


class _Tx:
    def __init__(self, conn, lock):
        self.conn, self.lock = conn, lock

    def __enter__(self):
        self.lock.acquire()
        self.conn.execute("BEGIN IMMEDIATE")
        return self.conn

    def __exit__(self, exc_type, exc, tb):
        try:
            self.conn.execute("ROLLBACK" if exc_type else "COMMIT")
        finally:
            self.lock.release()
        return False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
