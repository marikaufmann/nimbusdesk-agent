from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import httpx
import yaml

from ..settings import load_config, repo_root
from .run import AgentProcess, log


def load_mix() -> list[dict]:
    spec = yaml.safe_load((repo_root() / "config" / "evaluation.yaml").read_text(encoding="utf-8"))
    return spec["load"]["mix"]


def one_request(http: httpx.Client, url: str, item: dict, ns: str, n: int, phase: str) -> dict:
    token = os.environ[f"NIMBUS_TOKEN_{item['user'].upper()}"]
    h = {"Authorization": f"Bearer {token}", "X-Test-Namespace": ns}
    out = {"n": n, "phase": phase, "user": item["user"], "text": item["text"], "http_status": None,
           "state": None, "ttft_s": None, "duration_s": None, "server": {}}
    started = time.perf_counter()
    out["started_at"] = round(time.time(), 3)
    try:
        cid = http.post(f"{url}/v1/conversations", headers=h).json()["conversation_id"]
        t0 = time.perf_counter()
        with http.stream("POST", f"{url}/v1/conversations/{cid}/messages", json={"text": item["text"]},
                         headers={**h, "Idempotency-Key": f"load-{uuid.uuid4().hex}"}) as r:
            out["http_status"] = r.status_code
            if r.status_code != 200:
                r.read()
                out["state"] = "rejected"
                out["error"] = r.json().get("error", {}).get("code")
                out["retry_after"] = r.headers.get("retry-after")
            else:
                event = None
                for line in r.iter_lines():
                    if line.startswith("event:"):
                        event = line.split(": ", 1)[1]
                    elif line.startswith("data:"):
                        data = json.loads(line[6:])
                        if event == "text" and out["ttft_s"] is None and data["delta"].strip():
                            out["ttft_s"] = round(time.perf_counter() - t0, 3)
                        elif event == "error":
                            out["error"] = data.get("code")
                        elif event == "done":
                            out["state"] = data["state"]
                            out["server"] = {k: data.get(k) for k in (
                                "ttft_s", "duration_s", "llm_calls", "tool_calls", "prompt_tokens",
                                "completion_tokens", "cost", "request_id")}
        out["duration_s"] = round(time.perf_counter() - t0, 3)
        rid = out["server"].get("request_id")
        if rid:
            m = http.get(f"{url}/v1/requests/{rid}", headers=h).json().get("metrics") or {}
            out["server"]["llm_retries"] = m.get("llm_retries")
            out["server"]["queued_s"] = round(sum(c.get("queued_s") or 0 for c in m.get("llm", [])), 3)
    except httpx.HTTPError as e:
        out["state"] = "client_error"
        out["error"] = type(e).__name__
        out["duration_s"] = round(time.perf_counter() - started, 3)
    return out


def p95(xs: list[float]) -> float | None:
    if len(xs) < 2:
        return xs[0] if xs else None
    return round(statistics.quantiles(xs, n=20)[18], 3)


def summarize(rows: list[dict]) -> dict:
    ttft = [r["ttft_s"] for r in rows if r["ttft_s"] is not None]
    dur = [r["duration_s"] for r in rows if r["state"] == "completed"]
    errors = [r for r in rows if r["state"] != "completed"]
    return {"requests": len(rows), "completed": len(rows) - len(errors),
            "error_rate": round(len(errors) / len(rows), 3) if rows else None,
            "errors": sorted({str(r.get("error") or r["state"]) for r in errors}),
            "rejected_429": sum(r["http_status"] == 429 for r in rows),
            "ttft_median_s": round(statistics.median(ttft), 3) if ttft else None,
            "ttft_p95_s": p95(ttft), "duration_median_s": round(statistics.median(dur), 3) if dur else None,
            "duration_p95_s": p95(dur),
            "llm_retries": sum((r["server"].get("llm_retries") or 0) for r in rows),
            "queued_median_s": round(statistics.median([r["server"].get("queued_s") or 0 for r in rows]), 3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="load")
    ap.add_argument("--config", default=os.environ.get("CONFIG", "baseline"))
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--requests", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--port", type=int, default=8100)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    mix = load_mix()
    ns = f"load-{uuid.uuid4().hex[:6]}"
    agent = AgentProcess(cfg.name, args.port)
    agent.start()
    started_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    try:
        with httpx.Client(timeout=httpx.Timeout(10, read=300), limits=httpx.Limits(max_connections=32)) as http:
            warm = []
            for i in range(args.warmup):
                warm.append(one_request(http, agent.url, mix[i % len(mix)], ns, i, "warmup"))
                log(f"прогрев {i + 1}/{args.warmup}: {warm[-1]['state']}")
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futures = [pool.submit(one_request, http, agent.url, mix[i % len(mix)], ns, i, "measured")
                           for i in range(args.requests)]
                rows = []
                for f in futures:
                    rows.append(f.result())
                    r = rows[-1]
                    log(f"запрос {r['n'] + 1}/{args.requests}: {r['state']} ttft={r['ttft_s']} всего={r['duration_s']}")
            wall = round(time.perf_counter() - t0, 3)
    finally:
        agent.stop()
    summary = summarize(rows)
    summary["wall_s"] = wall
    report = {"kind": "load", "config": cfg.name, "config_version": cfg.version, "config_fingerprint": cfg.fingerprint(),
              "model": os.environ.get("LLM_MODEL"), "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
              "concurrency": args.concurrency, "warmup": args.warmup, "started_at": started_at,
              "server_limits": {k: cfg.limits.get(k) for k in ("max_concurrent_requests", "queue_wait_s")},
              "llm_requests_per_minute": cfg.llm.get("requests_per_minute"),
              "mix": mix, "summary": summary, "warmup_rows": warm, "rows": rows}
    print(json.dumps(report, ensure_ascii=False, indent=1))
    log(f"\nпараллелизм {args.concurrency}: {json.dumps(summary, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
