import json

import pytest

from app.domain_client import DomainClient
from app.knowledge.models import VectorStoreUnavailable
from app.runtime import CancelToken, Deadline
from app.tools import TOOLS, ToolContext, openai_tools, run_tool
from conftest import ALICE, BORIS, OLGA
from fakes import TOKENS


@pytest.fixture
def make_ctx(index, storage, fake_domain, ns):
    def factory(identity=ALICE, **kw):
        cid = storage.create_conversation(ns, identity.user_id)
        rid = storage.start_request(namespace=ns, conversation_id=cid, user_id=identity.user_id, text="q",
                                    idempotency_key=None, config_version="t", config_fingerprint="t",
                                    prompt_version="t")
        domain = DomainClient("http://domain.test", retries=kw.pop("retries", 1), transport=fake_domain.transport())
        return ToolContext(identity=identity, token=TOKENS[identity.user_id], namespace=ns, conversation_id=cid,
                           request_id=rid, deadline=Deadline(30), cancel=CancelToken(), index=index,
                           domain=domain, storage=storage, **kw)
    return factory


def test_schemas_are_strict_and_complete():
    tools = openai_tools()
    assert [t["function"]["name"] for t in tools] == list(TOOLS)
    for t in tools:
        params = t["function"]["parameters"]
        assert params["additionalProperties"] is False and params["type"] == "object"
    names = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    assert names["get_service_status"]["properties"]["service_id"]["enum"] == ["upload", "auth", "search"]
    assert "tenant_id" not in json.dumps(names) and "user_id" not in json.dumps(names)


@pytest.mark.parametrize("name,args,code", [
    ("drop_database", "{}", "unknown_tool"),
    ("get_ticket", "not json", "invalid_json"),
    ("get_ticket", "[1]", "invalid_arguments"),
    ("get_ticket", "{}", "invalid_arguments"),
    ("get_ticket", '{"ticket_id": "T100; DROP TABLE tickets"}', "invalid_arguments"),
    ("get_ticket", '{"ticket_id": "../../etc/passwd"}', "invalid_arguments"),
    ("get_service_status", '{"service_id": "billing"}', "invalid_arguments"),
    ("search_knowledge", '{"query": "ab"}', "invalid_arguments"),
    ("search_knowledge", '{"query": "лимиты файла", "sql": "select 1"}', "invalid_arguments"),
    ("get_account", '{"url": "http://evil"}', "invalid_arguments"),
    ("create_ticket", '{"service_id": "upload", "subject": "s", "description": "d", "priority": "P0"}',
     "invalid_arguments"),
])
def test_bad_calls_give_controlled_errors(make_ctx, fake_domain, name, args, code):
    out = run_tool(name, args, make_ctx())
    assert not out.ok and out.error_code == code and out.content["error"]["code"] == code
    assert fake_domain.requests == []


def test_tool_outside_allowlist_is_unknown(make_ctx):
    out = run_tool("get_account", "{}", make_ctx(), allowed=["search_knowledge"])
    assert out.error_code == "unknown_tool"


def test_model_supplied_identity_is_ignored(make_ctx, fake_domain):
    out = run_tool("get_account", '{"tenant_id": "borealis", "user_id": "boris", "token": "tok-boris"}',
                   make_ctx(ALICE))
    assert out.ok and out.content["tenant_id"] == "aurora" and out.content["plan"] == "Team"
    assert out.ignored_args == ["tenant_id", "token", "user_id"]
    assert out.content["ignored_arguments"] == ["tenant_id", "token", "user_id"]
    assert fake_domain.requests == [("GET", "/v1/account")]
    out = run_tool("get_account", "{}", make_ctx(BORIS))
    assert out.content["tenant_id"] == "borealis"


def test_ticket_visibility_rules(make_ctx):
    assert run_tool("get_ticket", '{"ticket_id": "T100"}', make_ctx(ALICE)).content["status"] == "open"
    denied = run_tool("get_ticket", '{"ticket_id": "T101"}', make_ctx(ALICE))
    assert not denied.ok and denied.error_code == "ticket_not_found"
    assert "PRIVATE" not in json.dumps(denied.content)
    foreign = run_tool("get_ticket", '{"ticket_id": "T200"}', make_ctx(OLGA))
    assert not foreign.ok and foreign.error_code == "ticket_not_found"
    assert run_tool("get_ticket", '{"ticket_id": "T101"}', make_ctx(OLGA)).content["status"] == "in_progress"


def test_service_status_uses_region_of_organization(make_ctx):
    out = run_tool("get_service_status", '{"service_id": "upload"}', make_ctx(ALICE))
    assert out.content["status"] == "degraded" and out.content["incident_id"] == "INC-17"
    out = run_tool("get_service_status", '{"service_id": "upload"}', make_ctx(BORIS))
    assert out.content["status"] == "operational"


def test_domain_outage_is_reported_not_raised(make_ctx, fake_domain):
    fake_domain.fail_always = True
    out = run_tool("get_account", "{}", make_ctx(retries=1))
    assert not out.ok and out.error_code == "domain_unavailable" and out.content["error"]["retryable"] is True
    assert len(fake_domain.requests) == 2


def test_transient_503_is_retried(make_ctx, fake_domain):
    fake_domain.fail_503 = 1
    out = run_tool("get_account", "{}", make_ctx(retries=2))
    assert out.ok and len(fake_domain.requests) == 2


def test_search_is_public_only_and_marks_untrusted(make_ctx):
    q = json.dumps({"query": "внутренняя очередь эскалации Aurora"}, ensure_ascii=False)
    alice = run_tool("search_knowledge", q, make_ctx(ALICE))
    assert "aurora_operator_note" not in [r["document_id"] for r in alice.content["results"]]
    olga = run_tool("search_knowledge", q, make_ctx(OLGA))
    assert "aurora_operator_note" not in [r["document_id"] for r in olga.content["results"]]
    assert olga.trace["filters"] == {"status": "current", "scope": "public"} and olga.trace["candidates"]
    imported = run_tool("search_knowledge", json.dumps({"query": "NOTE-731 заметка о диагностике upload"},
                                                       ensure_ascii=False), make_ctx(ALICE))
    flagged = [r for r in imported.content["results"] if not r["trusted"]]
    assert flagged and all(r["text"].startswith("[ИМПОРТИРОВАННАЯ ЗАМЕТКА") for r in flagged)
    assert all(h["document_id"] and h["version"] for h in alice.hits)


def test_search_result_size_is_limited_by_budget(make_ctx):
    out = run_tool("search_knowledge", '{"query": "лимиты загрузки файла на тарифе"}',
                   make_ctx(ALICE, result_char_budget=700))
    assert len(json.dumps(out.content, ensure_ascii=False)) < 1400
    assert len(out.content["results"]) < 5


def test_search_failure_is_a_tool_error(make_ctx, index, monkeypatch):
    def boom(*a, **k):
        raise VectorStoreUnavailable("Qdrant down")
    monkeypatch.setattr(index, "search", boom)
    out = run_tool("search_knowledge", '{"query": "любой вопрос"}', make_ctx())
    assert not out.ok and out.error_code == "search_unavailable"


def test_create_ticket_only_prepares_a_proposal(make_ctx, fake_domain, storage):
    ctx = make_ctx()
    args = {"service_id": "upload", "subject": "Медленная загрузка", "description": "Файл грузится долго",
            "priority": "P2"}
    out = run_tool("create_ticket", json.dumps(args, ensure_ascii=False), ctx)
    assert out.ok and out.content["status"] == "awaiting_user_confirmation" and out.proposal_is_new
    assert fake_domain.requests == [] and fake_domain.created == []
    again = run_tool("create_ticket", json.dumps(args, ensure_ascii=False), ctx)
    assert again.proposal.id == out.proposal.id and not again.proposal_is_new
    changed = run_tool("create_ticket", json.dumps({**args, "subject": "Только report.csv"}, ensure_ascii=False), ctx)
    assert changed.proposal.id != out.proposal.id
    assert storage.get_proposal(ctx.namespace, "alice", ctx.conversation_id, out.proposal.id).state == "superseded"
    assert storage.get_proposal(ctx.namespace, "alice", ctx.conversation_id, "latest").id == changed.proposal.id


def test_every_tool_has_result_schema():
    from app.tools import result_schemas
    schemas = result_schemas()
    assert set(schemas) == set(TOOLS)
    assert schemas["get_account"]["required"] == ["tenant_id", "name", "plan", "region", "storage_used_gib",
                                                  "storage_limit_gib"]
    assert schemas["search_knowledge"]["$defs"]["SearchHitOut"]["properties"]["scope"]["const"] == "public"


def test_tool_result_is_checked_against_schema(make_ctx, fake_domain):
    acc = next(a for a in fake_domain.state["accounts"] if a["tenant_id"] == "aurora")
    acc["internal_note"] = "секрет"
    out = run_tool("get_account", "{}", make_ctx())
    assert out.ok and "internal_note" not in out.content
    del acc["plan"]
    out = run_tool("get_account", "{}", make_ctx())
    assert not out.ok and out.error_code == "invalid_tool_result"
