#!/usr/bin/env python3
import secrets
import sys
from pathlib import Path

env = Path(__file__).resolve().parents[1] / ".env"
if env.exists():
    print(".env уже существует, не меняю")
    sys.exit(0)

lines = [f"NIMBUS_TOKEN_{user.upper()}={secrets.token_urlsafe(24)}"
         for user in ("alice", "anton", "olga", "boris")]
lines += [
    "NIMBUS_ADMIN_TOKEN=" + secrets.token_urlsafe(24),
    "NIMBUS_TEST_MODE=1",
    "POSTGRES_USER=nimbus",
    "POSTGRES_DB=nimbus",
    "POSTGRES_PASSWORD=" + secrets.token_urlsafe(18),
    "LLM_BASE_URL=",
    "LLM_API_KEY=",
    "LLM_MODEL=",
    "",
]
env.write_text("\n".join(lines), encoding="utf-8")
env.chmod(0o600)
print(f"Создан {env}")
