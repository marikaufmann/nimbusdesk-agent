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
    config_dir: Path | None = None

    @property
    def version(self) -> str:
        return self.raw["config_version"]

    @property
    def retrieval(self) -> dict:
        return self.raw["retrieval"]

    @property
    def llm(self) -> dict:
        return self.raw.get("llm", {})

    @property
    def limits(self) -> dict:
        return self.raw.get("limits", {})

    @property
    def tools(self) -> dict:
        return self.raw.get("tools", {})

    @property
    def memory(self) -> dict:
        return self.raw.get("memory", {})

    @property
    def pricing(self) -> dict:
        return self.raw.get("pricing", {})

    @property
    def prompt_version(self) -> str:
        return self.raw.get("prompt", {}).get("version", "none")

    def prompt_text(self) -> str:
        name = self.raw.get("prompt", {}).get("file")
        if not name or self.config_dir is None:
            return ""
        return (self.config_dir / name).read_text(encoding="utf-8")

    def fingerprint(self) -> str:
        blob = json.dumps(self.raw, sort_keys=True, ensure_ascii=False) + "\x1f" + self.prompt_text()
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def load_config(name: str | None = None) -> AgentConfig:
    name = name or os.environ.get("CONFIG", "baseline")
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"недопустимое имя конфигурации: {name!r}")
    config_dir = Path(os.environ.get("NIMBUS_CONFIG_DIR") or repo_root() / "config")
    path = config_dir / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"нет файла конфигурации {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    parent = raw.pop("extends", None)
    if parent:
        raw = merge(load_config(parent).raw, raw)
    return AgentConfig(name, raw, config_dir)


def merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        out[key] = merge(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return out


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


def domain_url() -> str:
    return os.environ.get("DOMAIN_URL", "http://domain:8001")


def chat_client_kwargs(llm_cfg: dict) -> dict:
    return {"connect_timeout": float(llm_cfg.get("connect_timeout_s", 5)),
            "read_timeout": float(llm_cfg.get("read_timeout_s", 60)),
            "strip_think": bool(llm_cfg.get("strip_think", True)),
            "requests_per_minute": int(llm_cfg.get("requests_per_minute", 0)),
            "rate_limit_retries": int(llm_cfg.get("rate_limit_retries", 2)),
            "rate_limit_backoff_s": float(llm_cfg.get("rate_limit_backoff_s", 5)),
            "rate_limit_backoff_max_s": float(llm_cfg.get("rate_limit_backoff_max_s", 30))}


def llm_env() -> tuple[str, str, str]:
    return (os.environ.get("LLM_BASE_URL", "").strip(), os.environ.get("LLM_API_KEY", "").strip(),
            os.environ.get("LLM_MODEL", "").strip())
