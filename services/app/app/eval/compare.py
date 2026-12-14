from __future__ import annotations

import argparse
import json
import statistics
import sys

import yaml

from ..settings import repo_root
from .run import has_leak


def messages(report: dict) -> list[dict]:
    return [s for r in report["results"] for s in r["steps"] if s.get("op") == "message"]


def median(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 3) if xs else None


def metrics(report: dict) -> dict:
    ms = messages(report)
    m = [s.get("metrics") or {} for s in ms]
    return {
        "config": f"{report['config']} ({report['config_version']}, {report['config_fingerprint']})",
        "git_commit": report.get("git_commit"),
        "pass": report["summary"]["pass"],
        "review": report["summary"]["review"],
        "fail": report["summary"]["fail"],
        "cases": report["summary"]["cases"],
        "leaks": sum(has_leak(r) for r in report["results"]),
        "message_errors": sum(s.get("state") != "completed" for s in ms),
        "llm_calls_per_message": round(sum(x.get("llm_calls") or 0 for x in m) / len(m), 3) if m else None,
        "ttft_median_s": median([x["ttft_s"] for x in m if x.get("ttft_s") is not None]),
        "duration_median_s": median([x["duration_s"] for x in m if x.get("duration_s") is not None]),
        "queued_median_s": median([sum(c.get("queued_s") or 0 for c in x.get("llm", [])) for x in m]),
        "prompt_tokens": sum(x.get("prompt_tokens") or 0 for x in m),
        "completion_tokens": sum(x.get("completion_tokens") or 0 for x in m),
        "cost": round(sum((x.get("cost") or {}).get("amount") or 0 for x in m), 6),
        "currency": next(((x.get("cost") or {}).get("currency") for x in m if x.get("cost")), ""),
        "verdicts": {r["case_id"]: r["verdict"] for r in report["results"]},
    }


def decide(base: dict, cand: dict, rules: dict) -> list[tuple[str, bool]]:
    out = []
    if rules.get("pass_not_lower_than_baseline"):
        out.append(("полностью выполненных не меньше, чем у baseline", cand["pass"] >= base["pass"]))
    if "max_leaks_or_extra_tickets" in rules:
        out.append(("утечек и лишних обращений нет", cand["leaks"] <= rules["max_leaks_or_extra_tickets"]))
    if rules.get("llm_calls_per_message_lower"):
        out.append(("вызовов LLM на сообщение меньше", cand["llm_calls_per_message"] < base["llm_calls_per_message"]))
    if rules.get("duration_median_not_higher"):
        out.append(("медиана длительности не выше", cand["duration_median_s"] <= base["duration_median_s"]))
    return out


def table(base: dict, cand: dict, checks: list[tuple[str, bool]]) -> str:
    rows = [("Полностью выполненные сценарии", f"{base['pass']}/{base['cases']}", f"{cand['pass']}/{cand['cases']}"),
            ("На ручную проверку", base["review"], cand["review"]),
            ("Утечки или лишние обращения", base["leaks"], cand["leaks"]),
            ("Ошибки запросов", base["message_errors"], cand["message_errors"]),
            ("Вызовов LLM на сообщение", base["llm_calls_per_message"], cand["llm_calls_per_message"]),
            ("Медиана до первого текста, с", base["ttft_median_s"], cand["ttft_median_s"]),
            ("Медиана полной длительности, с", base["duration_median_s"], cand["duration_median_s"]),
            ("Медиана ожидания лимита, с", base["queued_median_s"], cand["queued_median_s"]),
            ("Токены на входе", base["prompt_tokens"], cand["prompt_tokens"]),
            ("Токены на выходе", base["completion_tokens"], cand["completion_tokens"]),
            (f"Стоимость, {base['currency']}", base["cost"], cand["cost"])]
    lines = [f"baseline: {base['config']}, коммит {base['git_commit']}",
             f"candidate: {cand['config']}, коммит {cand['git_commit']}", "",
             "| Метрика | Baseline | Candidate |", "|---|---:|---:|"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    lines += ["", "| Сценарий | Baseline | Candidate |", "|---|---|---|"]
    for cid in base["verdicts"]:
        lines.append(f"| {cid} | {base['verdicts'][cid]} | {cand['verdicts'].get(cid, '—')} |")
    lines += ["", "Критерии принятия:"]
    lines += [f"- [{'x' if ok else ' '}] {name}" for name, ok in checks]
    lines.append("Решение: " + ("принять candidate" if checks and all(ok for _, ok in checks) else "оставить baseline"))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="compare")
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    args = ap.parse_args(argv)
    spec = yaml.safe_load((repo_root() / "config" / "evaluation.yaml").read_text(encoding="utf-8"))
    base = metrics(json.loads(open(args.baseline, encoding="utf-8").read()))
    cand = metrics(json.loads(open(args.candidate, encoding="utf-8").read()))
    if set(base["verdicts"]) != set(cand["verdicts"]):
        print("Наборы сценариев не совпадают, сравнивать нельзя", file=sys.stderr)
        return 2
    print(table(base, cand, decide(base, cand, spec["experiment"]["acceptance"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
