from __future__ import annotations

import json
import os
from pathlib import Path

from .knowledge.models import TrustedContext
from .settings import repo_root


def _state_path() -> Path:
    return Path(os.environ.get("NIMBUS_STATE_FILE") or repo_root() / "data" / "service_state.json")


def load_identities() -> dict[str, TrustedContext]:
    state = json.loads(_state_path().read_text(encoding="utf-8"))
    return {i["user_id"]: TrustedContext(i["user_id"], i["tenant_id"], i["role"])
            for i in state["identities"]}


def identity_from_state(user_id: str) -> TrustedContext:
    ids = load_identities()
    if user_id not in ids:
        raise SystemExit(f"неизвестный пользователь {user_id!r}; доступны: {', '.join(ids)}")
    return ids[user_id]
