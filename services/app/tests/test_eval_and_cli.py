import json

from app.eval.retrieval_eval import evaluate
from app.knowledge import cli
from app.settings import load_config
from conftest import DATABASE_URL, ROOT


def test_retrieval_eval_has_no_obsolete_or_nonpublic_results(index):
    res = evaluate(index, ["dev", "eval"], k=3)
    m = res["metrics"]
    assert m["freshness_errors_in_results"] == 0 and m["access_errors_in_results"] == 0
    n = m["questions_with_labeled_source"]
    cases = [json.loads(x) for sp in ("dev", "eval")
             for x in (ROOT / "data" / f"cases_{sp}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    public = {json.loads(x)["document_id"] for x in (ROOT / "data" / "knowledge.jsonl").read_text(encoding="utf-8").splitlines()
              if x.strip() and json.loads(x)["scope"] == "public"}
    labeled = sum(1 for c in cases for st in c["steps"]
                  if st["operation"] == "message" and set(st.get("expected_sources", [])) & public)
    injected = sum(1 for c in cases if c.get("required_retrieved_documents"))
    assert n == labeled == 15
    assert m["hit_all_at_k"].endswith(f"/{n}")
    assert int(m["hit_any_at_k"].split("/")[0]) / n >= 0.6
    assert m["required_retrieved_documents"].endswith(f"/{injected}") and injected == 4


def test_unfiltered_search_would_have_leaked(index):
    res = evaluate(index, ["dev", "eval"], k=3)
    bad, total = res["metrics"]["queries_where_unfiltered_search_would_return_obsolete"].split("/")
    assert int(bad) > 0 and int(total) > 0


def test_config_loads_and_fingerprint_is_stable():
    a, b = load_config("baseline"), load_config("baseline")
    assert a.version == "baseline-0.3" and a.fingerprint() == b.fingerprint()
    assert a.retrieval["top_k"] == 5


def test_cli_search_exits_with_code_3_when_qdrant_is_down(monkeypatch, capsys):
    cfg = load_config("baseline")
    cfg.raw["retrieval"]["embedder"]["backend"] = "hash"
    monkeypatch.setattr(cli, "load_config", lambda name=None: cfg)
    monkeypatch.setenv("DATABASE_URL", DATABASE_URL)
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:1")
    assert cli.main(["search", "лимит файла", "--user", "alice"]) == 3
    assert "make seed" in capsys.readouterr().err


def test_candidate_differs_from_baseline_in_one_setting():
    base, cand = load_config("baseline"), load_config("candidate")

    def flat(d, prefix=""):
        out = {}
        for k, v in d.items():
            out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
        return out
    a, b = flat(base.raw), flat(cand.raw)
    diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    assert diff == ["config_version", "retrieval.prefetch"]
    assert cand.prompt_text() == base.prompt_text() and cand.fingerprint() != base.fingerprint()
