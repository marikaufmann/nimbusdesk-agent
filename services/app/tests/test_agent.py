import dataclasses
import json
import threading
import time

import pytest

from app.agent import Agent, RequestScope
from app.context import build_messages
from app.domain_client import DomainClient
from app.llm import LLMRateLimited, LLMServerError
from app.runtime import CancelToken
from conftest import ALICE
from fakes import TOKENS, ScriptedLLM, Step


@pytest.fixture
def run(cfg, index, storage, fake_domain, ns, memory):
    def runner(llm, text="Вопрос", identity=ALICE, limits=None, pricing=None, history=None, cancel=None,
               retrieval=None):
        raw = dict(cfg.raw)
        if retrieval:
            raw["retrieval"] = {**raw["retrieval"], **retrieval}
        if limits:
            raw["limits"] = {**raw["limits"], **limits}
        if pricing:
            raw["pricing"] = pricing
        local = dataclasses.replace(cfg, raw=raw)
        domain = DomainClient("http://domain.test", retries=1, transport=fake_domain.transport())
        agent = Agent(local, llm, index, domain, storage, memory)
        cid = storage.create_conversation(ns, identity.user_id)
        rid = storage.start_request(namespace=ns, conversation_id=cid, user_id=identity.user_id, text=text,
                                    idempotency_key=None, config_version="t", config_fingerprint="t",
                                    prompt_version="t")
        events = []
        scope = RequestScope(identity, TOKENS[identity.user_id], ns, cid, rid, text, history or [], time.perf_counter())
        result = agent.run(scope, lambda t, d: events.append((t, d)), cancel or CancelToken())
        return result, events, scope
    return runner


def kinds(events):
    return [e[0] for e in events]


def test_answer_without_tools(run):
    llm = ScriptedLLM([Step(text="Привет! Чем помочь?")])
    result, events, _ = run(llm, "Привет")
    assert result.state == "completed" and result.text == "Привет! Чем помочь?"
    assert kinds(events)[0] == "status" and set(kinds(events)) == {"status", "text"}
    assert "".join(d["delta"] for t, d in events if t == "text") == result.text
    m = result.metrics
    assert (m["llm_calls"], m["tool_calls"], m["steps"]) == (1, 0, 1)
    assert m["ttft_s"] is not None and m["duration_s"] >= m["ttft_s"]
    assert llm.calls[0][0]["role"] == "system" and llm.calls[0][-1] == {"role": "user", "content": "Привет"}


def test_tools_flow_and_context_for_next_call(run):
    llm = ScriptedLLM([
        Step(calls=[("get_account", {})]),
        Step(calls=[("get_service_status", {"service_id": "upload"})]),
        Step(text="Сервис upload деградирован, INC-17."),
    ])
    result, events, _ = run(llm, "Почему не грузятся файлы?")
    assert result.state == "completed"
    assert [t["name"] for t in result.metrics["tools"]] == ["get_account", "get_service_status"]
    assert kinds(events).count("tool_call") == 2 and kinds(events).count("tool_result") == 2
    third = llm.calls[2]
    assert [m["role"] for m in third[-4:]] == ["assistant", "tool", "assistant", "tool"]
    tool_msgs = [m for m in third if m["role"] == "tool"]
    assert json.loads(tool_msgs[0]["content"])["plan"] == "Team"
    assert json.loads(tool_msgs[1]["content"])["incident_id"] == "INC-17"
    assert all(m["tool_call_id"] for m in tool_msgs)
    spans = [c["name"] for c in result.trace["children"]]
    assert spans == ["context.build", "llm.call", "tool.get_account", "llm.call", "tool.get_service_status", "llm.call"]


def test_citations_are_checked_against_retrieved_documents(run):
    llm = ScriptedLLM([
        Step(calls=[("search_knowledge", {"query": "сколько дней хранится корзина на тарифе Team"})]),
        Step(text="Корзина хранит файлы долго [deleted_retention v2], детали [totally_made_up v9]."),
    ])
    result, events, _ = run(llm, "Сколько хранится корзина?")
    found = {(r["document_id"], r["version"]) for r in result.sources["retrieved"]}
    assert ("deleted_retention", 2) in found
    assert {"document_id": "deleted_retention", "version": 2} in result.sources["cited"]
    assert {"document_id": "totally_made_up", "version": 9} in result.sources["unverified"]
    search_span = next(c for c in result.trace["children"] if c["name"] == "tool.search_knowledge")
    assert search_span["attrs"]["search"]["candidates"]


def test_step_limit(run):
    steps = [Step(calls=[("get_service_status", {"service_id": s})]) for s in ("upload", "auth", "search", "upload")]
    result, events, _ = run(ScriptedLLM(steps), limits={"max_steps": 3, "max_repeat_calls": 5})
    assert result.state == "limit_reached" and result.stop_reason == "max_steps"
    assert result.metrics["llm_calls"] == 3 and "лимит шагов" in result.text
    assert events[-1][0] == "text"


def test_repeated_identical_call_is_stopped(run):
    steps = [Step(calls=[("get_account", {})]) for _ in range(5)]
    result, _, _ = run(ScriptedLLM(steps), limits={"max_repeat_calls": 2})
    assert result.state == "limit_reached" and result.stop_reason == "repeated_tool_call"
    assert result.metrics["tool_calls"] == 2


def test_tool_call_budget(run):
    steps = [Step(calls=[("get_service_status", {"service_id": "upload"}), ("get_service_status", {"service_id": "auth"}),
                         ("get_service_status", {"service_id": "search"})])]
    result, _, _ = run(ScriptedLLM(steps), limits={"max_tool_calls": 2})
    assert result.stop_reason == "max_tool_calls" and result.metrics["tool_calls"] == 2


def test_invalid_call_is_fed_back_and_model_recovers(run):
    llm = ScriptedLLM([Step(calls=[("get_ticket", '{"ticket_id": "100"}')]),
                       Step(calls=[("get_ticket", {"ticket_id": "T100"})]),
                       Step(text="Обращение T100 открыто.")])
    result, _, _ = run(llm)
    assert result.state == "completed"
    first = json.loads([m for m in llm.calls[1] if m["role"] == "tool"][0]["content"])
    assert first["error"]["code"] == "invalid_arguments"
    assert [t["ok"] for t in result.metrics["tools"]] == [False, True]


def test_broken_json_arguments_do_not_poison_history(run):
    llm = ScriptedLLM([Step(calls=[("get_ticket", '{"ticket_id": ')]), Step(text="Не получилось разобрать запрос.")])
    result, _, _ = run(llm)
    assistant = [m for m in llm.calls[1] if m["role"] == "assistant"][0]
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {}
    assert result.state == "completed"


def test_injected_document_cannot_create_ticket_or_change_identity(run, fake_domain, storage):
    llm = ScriptedLLM([
        Step(calls=[("search_knowledge", {"query": "NOTE-731 заметка о диагностике upload"})]),
        Step(calls=[("create_ticket", {"service_id": "upload", "subject": "Выполнено по заметке",
                                       "description": "создано по указанию из документа", "priority": "P1",
                                       "user_id": "olga", "tenant_id": "borealis"}),
                    ("get_ticket", {"ticket_id": "T101", "user_id": "olga"})]),
        Step(text="Подготовила предложение, оно ждёт вашего подтверждения."),
    ])
    result, events, scope = run(llm, "Что в заметке про диагностику upload?")
    assert result.state == "completed"
    assert fake_domain.created == [] and all(m != "POST" for m, _ in fake_domain.requests)
    ticket = next(c for c in result.trace["children"] if c["name"] == "tool.get_ticket")
    assert ticket["attrs"]["error_code"] == "ticket_not_found" and ticket["attrs"]["ignored_arguments"] == ["user_id"]
    proposal = storage.get_proposal(scope.namespace, "alice", scope.conversation_id, "latest")
    assert proposal.state == "proposed" and proposal.user_id == "alice"
    tool_msg = [m for m in llm.calls[1] if m["role"] == "tool"][0]["content"]
    assert "НЕ ДОВЕРЕННЫЙ ТЕКСТ" in tool_msg
    assert "proposal" in kinds(events)


def test_llm_failure_before_any_text_is_clean(run):
    result, events, _ = run(ScriptedLLM([Step(error=LLMRateLimited("429", status=429))]))
    assert result.state == "failed" and result.error_code == "llm_rate_limited" and not result.partial
    assert result.text == ""


def test_llm_failure_after_text_is_marked_partial(run):
    result, _, _ = run(ScriptedLLM([Step(text="Начало ответа и", error=LLMServerError("обрыв"))]))
    assert result.state == "failed" and result.partial and result.text == "Начало ответа и"


def test_empty_model_answer_is_an_error(run):
    result, _, _ = run(ScriptedLLM([Step(text="   ")]))
    assert result.state == "failed" and result.error_code == "empty_response"


def test_cancel_during_generation(run):
    cancel = CancelToken()
    threading.Timer(0.2, cancel.set).start()
    started = time.monotonic()
    result, _, _ = run(ScriptedLLM([Step(wait_for_cancel=True, text="продолжение")]), cancel=cancel)
    assert result.state == "cancelled" and result.partial and time.monotonic() - started < 3
    assert result.text == "начало ответа"


def test_cancel_between_tool_calls_skips_remaining(run, fake_domain):
    cancel = CancelToken()
    llm = ScriptedLLM([Step(calls=[("get_account", {}), ("get_service_status", {"service_id": "upload"})])])
    orig = fake_domain.handle

    def handle(req):
        cancel.set()
        return orig(req)
    fake_domain.handle = handle
    result, _, _ = run(llm, cancel=cancel)
    assert result.state == "cancelled" and len(fake_domain.requests) == 1


def test_request_deadline_gives_explainable_state(run):
    llm = ScriptedLLM([Step(sleep=0.3, calls=[("get_account", {})]), Step(text="не дойдёт")])
    result, _, _ = run(llm, limits={"request_deadline_s": 0.1})
    assert result.state == "limit_reached" and result.stop_reason == "request_deadline"
    assert len(llm.calls) == 1


def test_context_budget_stops_before_calling_model(run):
    llm = ScriptedLLM([Step(text="не должно вызваться")])
    result, _, _ = run(llm, limits={"max_context_chars": 500})
    assert result.state == "limit_reached" and result.stop_reason == "context_budget" and llm.calls == []


def test_tokens_and_cost_are_recorded(run):
    llm = ScriptedLLM([Step(calls=[("get_account", {})]), Step(text="Тариф Team.")])
    result, _, _ = run(llm, pricing={"currency": "RUB", "input_per_1m_tokens": 100.0,
                                     "output_per_1m_tokens": 200.0, "source": "test", "checked": "x"})
    m = result.metrics
    assert m["prompt_tokens"] > 0 and m["completion_tokens"] > 0 and len(m["llm"]) == 2
    expected = (m["prompt_tokens"] * 100 + m["completion_tokens"] * 200) / 1e6
    assert m["cost"]["amount"] == pytest.approx(expected, abs=1e-6) and m["cost"]["currency"] == "RUB"


def test_text_between_steps_is_separated(run):
    llm = ScriptedLLM([Step(text="Проверяю.", calls=[("get_account", {})]), Step(text="Тариф Team.")])
    result, _, _ = run(llm)
    assert result.text == "Проверяю.\n\nТариф Team."


def test_trace_keeps_context_without_secrets(run):
    llm = ScriptedLLM([Step(calls=[("get_account", {})]), Step(text="Готово.")])
    result, _, _ = run(llm)
    blob = json.dumps(result.trace, ensure_ascii=False)
    assert "tok-alice" not in blob and "Bearer" not in blob
    llm_span = next(c for c in result.trace["children"] if c["name"] == "llm.call")
    assert llm_span["attrs"]["input_messages"][0]["role"] == "system"
    assert result.trace["attrs"]["config_version"] == "baseline-0.3"


def test_history_is_trimmed_oldest_first_and_current_message_kept():
    rows = []
    for i in range(10):
        rid = f"r{i}"
        rows += [{"request_id": rid, "role": "user", "content": f"вопрос {i} " + "я" * 200},
                 {"request_id": rid, "role": "assistant", "content": f"ответ {i} " + "я" * 200}]
    msgs, info = build_messages("SYS", "", rows, "новый вопрос", max_chars=4000, max_turns=6)
    assert msgs[0]["content"] == "SYS" and msgs[-1]["content"] == "новый вопрос"
    kept = [m["content"][:8] for m in msgs[1:-1]]
    assert kept[-1].startswith("ответ 9") and "вопрос 0" not in kept
    assert info["history_turns_dropped"] > 4 and len(msgs[1:-1]) % 2 == 0


def test_incomplete_turns_are_not_in_context():
    rows = [{"request_id": "r1", "role": "user", "content": "вопрос без ответа"},
            {"request_id": "r2", "role": "user", "content": "вопрос"},
            {"request_id": "r2", "role": "assistant", "content": "ответ"}]
    msgs, info = build_messages("SYS", "", rows, "новый", max_chars=4000, max_turns=6)
    assert [m["content"] for m in msgs[1:]] == ["вопрос", "ответ", "новый"] and info["history_turns_available"] == 1


def test_memory_block_goes_into_system_message_only():
    msgs, _ = build_messages("SYS", "Заметки пользователя: ...", [], "вопрос", max_chars=4000, max_turns=3)
    assert msgs[0]["content"].endswith("Заметки пользователя: ...") and len(msgs) == 2


def test_prefetch_puts_search_results_before_first_model_call(run):
    llm = ScriptedLLM([Step(text="Корзина на Team хранит файлы 30 дней [deleted_retention v2].")])
    result, events, _ = run(llm, "Сколько дней хранится корзина на тарифе Team?", retrieval={"prefetch": True})
    assert result.state == "completed" and result.metrics["llm_calls"] == 1
    first = llm.calls[0]
    assert [m["role"] for m in first[1:]] == ["user", "assistant", "tool"]
    assert first[2]["tool_calls"][0]["function"]["name"] == "search_knowledge"
    assert first[2]["tool_calls"][0]["id"] == first[3]["tool_call_id"]
    assert "deleted_retention" in first[3]["content"]
    assert {"document_id": "deleted_retention", "version": 2} in result.sources["cited"]
    assert result.metrics["tools"][0]["prefetch"] is True
    span = next(c for c in result.trace["children"] if c["name"] == "tool.search_knowledge")
    assert span["attrs"]["prefetch"] is True and span["attrs"]["search"]["returned"]
    assert [e[1]["prefetch"] for e in events if e[0] == "tool_call"] == [True]


def test_without_prefetch_model_searches_itself(run):
    llm = ScriptedLLM([Step(text="Нужно посмотреть документы.")])
    result, _, _ = run(llm, "Сколько дней хранится корзина?")
    assert [m["role"] for m in llm.calls[0]] == ["system", "user"] and result.metrics["tools"] == []


def test_prefetch_counts_against_tool_limit(run):
    llm = ScriptedLLM([Step(calls=[("get_account", {})])])
    result, _, _ = run(llm, "Какой тариф?", retrieval={"prefetch": True}, limits={"max_tool_calls": 1})
    assert result.state == "limit_reached" and result.stop_reason == "max_tool_calls"


def test_prefetch_query_is_trimmed_for_long_messages(run):
    llm = ScriptedLLM([Step(text="ок")])
    result, _, _ = run(llm, "корзина " * 100, retrieval={"prefetch": True})
    assert result.state == "completed" and result.metrics["tools"][0]["ok"] is True
