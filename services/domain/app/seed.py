import os

from .store import Store

store = Store(os.environ.get("NIMBUS_DB_PATH", "/data/domain.sqlite"),
              os.environ.get("NIMBUS_STATE_FILE", "/app/data/service_state.json"))
store.ensure_namespace("default")
tickets = store.list_tickets("default")
print(f"domain seed OK: tickets={len(tickets)} ({', '.join(t['ticket_id'] for t in tickets)})")
