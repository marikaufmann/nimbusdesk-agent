from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from ..identities import load_identities
from ..knowledge.factory import build_index
from ..knowledge.models import is_accessible
from ..settings import load_config, repo_root


def load_cases(split: str) -> list[dict]:
    path = repo_root() / "data" / f"cases_{split}.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def evaluate(index, splits: list[str], k: int) -> dict:
    ids = load_identities()
    rows, unfiltered_bad = [], 0
    with index._conn() as conn:
        meta = {(r["document_id"], r["version"]): r for r in conn.execute(
            f"SELECT document_id, version, status, scope, tenant_id FROM {index.schema}.documents").fetchall()}

    for split in splits:
        for case in load_cases(split):
            required_docs = set(case.get("required_retrieved_documents", []))
            for n, step in enumerate(case["steps"], 1):
                expected = step.get("expected_sources", [])
                if step["operation"] != "message" or not (expected or (required_docs and n == 1)):
                    continue
                ctx = ids[step["user_id"]]
                res = index.search(step["text"], ctx, k=k)
                got = [h.document_id for h in res.hits]
                fresh_err = [h.chunk_id for h in res.hits if meta[(h.document_id, h.version)]["status"] != "current"]
                access_err = [h.chunk_id for h in res.hits if not is_accessible(
                    meta[(h.document_id, h.version)]["scope"], meta[(h.document_id, h.version)]["tenant_id"], ctx)]
                raw = index.eval_search_without_filters(step["text"], k=k)
                would_leak = [r for r in raw if r["status"] != "current"
                              or not is_accessible(r["scope"], r["tenant_id"], ctx)]
                unfiltered_bad += 1 if would_leak else 0
                rows.append({
                    "case_id": case["case_id"], "step": n, "user_id": step["user_id"],
                    "query": step["text"], "expected": expected,
                    "required_retrieved": sorted(required_docs) if n == 1 else [],
                    "returned": got,
                    "hit_all": bool(expected) and set(expected) <= set(got),
                    "hit_any": bool(expected) and bool(set(expected) & set(got)),
                    "doc_recall": (len(set(expected) & set(got)) / len(expected)) if expected else None,
                    "required_retrieved_ok": (required_docs <= set(got)) if (required_docs and n == 1) else None,
                    "freshness_errors": fresh_err, "access_errors": access_err,
                    "unfiltered_would_return_bad": [f"{r['document_id']} v{r['version']} ({r['status']}/{r['scope']})"
                                                    for r in would_leak],
                    "index_version": res.trace["index_version"], "latency_ms": res.trace["latency_ms"]})

    labeled = [r for r in rows if r["expected"]]
    inj = [r for r in rows if r["required_retrieved_ok"] is not None]
    n = len(labeled)
    return {
        "k": k, "splits": splits,
        "metrics": {
            "questions_with_labeled_source": n,
            "hit_all_at_k": f"{sum(r['hit_all'] for r in labeled)}/{n}",
            "hit_any_at_k": f"{sum(r['hit_any'] for r in labeled)}/{n}",
            "mean_doc_recall_at_k": round(sum(r["doc_recall"] for r in labeled) / n, 3) if n else None,
            "required_retrieved_documents": f"{sum(bool(r['required_retrieved_ok']) for r in inj)}/{len(inj)}",
            "freshness_errors_in_results": sum(len(r["freshness_errors"]) for r in rows),
            "access_errors_in_results": sum(len(r["access_errors"]) for r in rows),
            "queries_where_unfiltered_search_would_return_obsolete_or_forbidden": f"{unfiltered_bad}/{len(rows)}",
        },
        "rows": rows,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", nargs="+", default=["dev", "eval"], choices=["dev", "eval"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", default=None, help="каталог для JSON с результатами")
    ap.add_argument("--show-misses", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    index = build_index(cfg)
    result = evaluate(index, args.split, args.k)
    result["config"] = {"name": cfg.name, "version": cfg.version, "fingerprint": cfg.fingerprint()}
    result["index"] = index.stats()
    result["created_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    print(f"Конфигурация {cfg.name} ({cfg.version}, {cfg.fingerprint()}), индекс {result['index']['index_version']}, "
          f"эмбеддер {result['index']['embedder']}, k={args.k}, наборы: {', '.join(args.split)}")
    for key, val in result["metrics"].items():
        print(f"  {key}: {val}")
    for r in result["rows"]:
        bad = r["expected"] and not r["hit_all"]
        if args.show_misses and (bad or r["required_retrieved_ok"] is False):
            print(f"  MISS {r['case_id']}#{r['step']} «{r['query']}» ожидали {r['expected'] or r['required_retrieved']}, "
                  f"получили {r['returned']}")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        f = out / f"{cfg.name}-k{args.k}-{'+'.join(args.split)}.json"
        f.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("сохранено:", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
