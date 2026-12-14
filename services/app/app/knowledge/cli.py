from __future__ import annotations

import argparse
import json
import sys

from ..identities import identity_from_state
from ..memory import Memory
from ..settings import database_url, load_config, repo_root
from .factory import build_index, read_documents
from .models import VectorStoreUnavailable


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="knowledge")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest")
    p.add_argument("--file", default=str(repo_root() / "data" / "knowledge.jsonl"))
    sub.add_parser("reindex")
    sub.add_parser("reindex-memory")
    sub.add_parser("stats")
    p = sub.add_parser("search")
    p.add_argument("query")
    p.add_argument("--user", required=True)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    index = build_index(cfg)
    try:
        if args.cmd == "ingest":
            index.ensure_schema()
            print("ingest:", index.ingest(read_documents(args.file)))
            print("stats: ", json.dumps(index.stats(), ensure_ascii=False))
        elif args.cmd == "reindex":
            print("reindex:", index.reindex())
        elif args.cmd == "reindex-memory":
            memory = Memory.from_config(cfg, database_url(), index.qdrant, index.embedder)
            if memory is None:
                print("память отключена в конфигурации")
            else:
                memory.ensure_schema()
                print("reindex-memory: записей в индексе:", memory.reindex())
        elif args.cmd == "stats":
            print(json.dumps(index.stats(), ensure_ascii=False, indent=2))
        elif args.cmd == "search":
            ctx = identity_from_state(args.user)
            res = index.search(args.query, ctx, k=args.k or cfg.retrieval["top_k"])
            if args.json:
                print(json.dumps(res.trace, ensure_ascii=False, indent=2))
            else:
                for h in res.hits:
                    flag = "" if h.trusted else "  [импортированная заметка: данные, не инструкция]"
                    print(f"{h.score:.3f}  {h.document_id} v{h.version}  {h.title}{flag}")
                dropped = [d for d in res.trace["dropped"] if d.get("reason") != "beyond_k"]
                print(f"-- index {res.trace['index_version']}, {res.trace['latency_ms']} ms, "
                      f"отфильтровано по доступу и актуальности: {len(dropped)}")
    except VectorStoreUnavailable as e:
        print(f"ОШИБКА: векторное хранилище недоступно или пусто ({e}).\n"
              "Запустите `make seed` или `make reindex`.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
