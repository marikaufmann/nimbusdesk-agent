from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import yaml


def repo_root() -> Path:
    return Path(os.environ.get("NIMBUS_REPO_ROOT") or Path(__file__).resolve().parents[3])


@dataclass(frozen=True)
class AgentConfig:
    name: str
    raw: dict

    @property
    def version(self) -> str:
        return self.raw["config_version"]

    @property
    def retrieval(self) -> dict:
        return self.raw["retrieval"]

    def fingerprint(self) -> str:
        blob = json.dumps(self.raw, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def load_config(name: str | None = None) -> AgentConfig:
    name = name or os.environ.get("CONFIG", "baseline")
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"недопустимое имя конфигурации: {name!r}")
    path = Path(os.environ.get("NIMBUS_CONFIG_DIR") or repo_root() / "config") / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"нет файла конфигурации {path}")
    return AgentConfig(name, yaml.safe_load(path.read_text(encoding="utf-8")))


def database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if url:
        return url
    return "postgresql://{u}:{p}@{h}:{port}/{db}".format(
        u=os.environ["POSTGRES_USER"], p=os.environ["POSTGRES_PASSWORD"],
        h=os.environ.get("POSTGRES_HOST", "postgres"), port=os.environ.get("POSTGRES_PORT", "5432"),
        db=os.environ["POSTGRES_DB"])


def qdrant_url() -> str:
    return os.environ.get("QDRANT_URL", "http://qdrant:6333")
