import os
from pathlib import Path

from app.store import Store

STATE = Path(os.environ.get("NIMBUS_REPO_ROOT") or Path(__file__).resolve().parents[3]) / "data" / "service_state.json"
ALICE = {"user_id": "alice", "tenant_id": "aurora", "role": "user"}
PAYLOAD = {"service_id": "upload", "subject": "s", "description": "d", "priority": "P2"}


def test_seed_is_idempotent_and_keeps_new_tickets(tmp_path):
    db = str(tmp_path / "d.sqlite")
    s1 = Store(db, str(STATE))
    s1.ensure_namespace("default")
    s1.ensure_namespace("default")
    assert len(s1.list_tickets("default")) == 3

    ticket, _ = s1.create_ticket("default", ALICE, "k1", PAYLOAD)

    s2 = Store(db, str(STATE))
    s2.ensure_namespace("default")
    ids = [t["ticket_id"] for t in s2.list_tickets("default")]
    assert ids == ["T100", "T101", "T200", ticket["ticket_id"]]
    again, replayed = s2.create_ticket("default", ALICE, "k1", PAYLOAD)
    assert replayed and again["ticket_id"] == ticket["ticket_id"]
