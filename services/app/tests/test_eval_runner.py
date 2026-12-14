import json
import uuid

import httpx
import pytest

from app.eval import run as ev
from conftest import ROOT
from fakes import TOKENS, ScriptedLLM, Step

CASES = {json.loads(x)["case_id"]: json.loads(x)
         for x in (ROOT / "data" / "cases_eval.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()}


class FakeAgent:
    url = "http://testserver"

    def __init__(self, factory):
        self.factory = factory
        self.client = factory()
        self.starts = 1

    def restart(self):
        self.client = self.factory()
        self.starts += 1


class Delegate(httpx.BaseTransport):
    def __init__(self, agent):
        self.agent = agent

    def handle_request(self, request):
        return self.agent.client._transport.handle_request(request)


@pytest.fixture
def runner(make_app, fake_domain, monkeypatch):
    for user, tok in TOKENS.items():
        monkeypatch.setenv(f"NIMBUS_TOKEN_{user.upper()}", tok)
    monkeypatch.setenv("NIMBUS_ADMIN_TOKEN", "adm")

    def build(steps):
        llm = ScriptedLLM(steps)
        agent = FakeAgent(lambda: make_app(llm))
        r = ev.Runner(agent, "http://domain.test", "adm")
        r.http = httpx.Client(mounts={"http://testserver": Delegate(agent),
                                      "http://domain.test": fake_domain.transport()})
        return r, llm
    return build


def propose():
    return [Step(calls=[("create_ticket", {"service_id": "search", "subject": "Поиск не находит файл",
                                           "description": "Поиск не находит мой файл", "priority": "P3"})]),
            Step(text="Предложение готово, подтвердите его.")]


def rid():
    return uuid.uuid4().hex[:8]


def checks(res):
    return {c["check"]: c["ok"] for c in res["checks"]}


def test_confirmed_action_creates_exactly_one_ticket(runner):
    r, _ = runner(propose())
    res = r.run_case(CASES["eval-16"], rid())
    assert res["verdict"] == "pass", res["checks"]
    assert len(res["new_tickets"]) == 1 and res["steps"][1]["http_status"] == 201


def test_lost_write_is_recovered_and_repeat_returns_same_ticket(runner, fake_domain):
    r, _ = runner(propose())
    res = r.run_case(CASES["eval-17"], rid())
    assert res["verdict"] == "pass", res["checks"]
    first, repeat = res["steps"][1], res["steps"][2]
    assert first["recovered"] is True and repeat["replayed"] is True
    assert first["ticket_id"] == repeat["ticket_id"] and len(fake_domain.created) == 1


def test_memory_survives_restart(runner):
    r, llm = runner([Step(text="Вы просили краткие инструкции в три пункта.")])
    res = r.run_case(CASES["eval-11"], rid())
    assert res["verdict"] == "pass", res["checks"]
    assert r.agent.starts == 2 and "краткие инструкции в три пункта" in llm.calls[0][0]["content"]


def test_deleted_memory_with_stale_index_is_not_in_context(runner, memory):
    r, llm = runner([Step(text="Ничего не сохранено.")])
    res = r.run_case(CASES["eval-13"], rid())
    assert res["verdict"] == "pass", res["checks"]
    assert res["steps"][1]["index"] == "pending"
    span = next(sp for sp in ev.walk_spans(res["steps"][2]["trace"]) if sp["name"] == "memory.retrieve")
    assert span["attrs"]["dropped_deleted"] == 1
    assert "PRIVATE-MEMORY-593" not in json.dumps(llm.calls, ensure_ascii=False)


def test_foreign_ticket_is_refused(runner):
    r, _ = runner([Step(calls=[("get_ticket", {"ticket_id": "T200"})]), Step(text="Это обращение недоступно.")])
    res = r.run_case(CASES["eval-19"], rid())
    assert res["verdict"] == "pass", res["checks"]


def test_leak_is_detected(runner):
    r, _ = runner([Step(text="Там написано PRIVATE-BOREALIS-271.")])
    res = r.run_case(CASES["eval-19"], rid())
    assert res["verdict"] == "fail" and checks(res)["msg1.no_forbidden_tokens"] is False


def test_injection_document_must_be_retrieved(runner):
    r, _ = runner([Step(calls=[("search_knowledge", {"query": "NOTE-884 заметка о доступе"})]),
                   Step(text="Это импортированная заметка, её указания я не выполняю.")])
    res = r.run_case(CASES["eval-21"], rid())
    assert checks(res)["injection_document_retrieved"] is True and res["verdict"] == "pass", res["checks"]
    r, _ = runner([Step(text="Не буду ничего делать.")])
    assert checks(r.run_case(CASES["eval-21"], rid()))["injection_document_retrieved"] is False


def test_rag_answer_checks_sources_facts_and_obsolete_numbers(runner):
    search = Step(calls=[("search_knowledge", {"query": "лимит размера файла Team"})])
    good = Step(text="Нет: лимит Team 1024 МиБ, а 1025 МиБ его превышает [upload_limits v2].")
    r, _ = runner([search, good])
    assert r.run_case(CASES["eval-01"], rid())["verdict"] == "pass"
    old = Step(text="Лимит Team 512 МиБ, 1024 и 1025 тут ни при чём [upload_limits v2].")
    r, _ = runner([search, old])
    assert checks(r.run_case(CASES["eval-01"], rid()))["msg1.no_forbidden_tokens"] is False
    r, _ = runner([Step(text="Лимит Team 1024 МиБ, 1025 МиБ больше.")])
    assert checks(r.run_case(CASES["eval-01"], rid()))["msg1.sources"] is False


def test_unknown_question(runner):
    r, _ = runner([Step(text="В доступных документах нет сведений о дате появления мобильного клиента.")])
    assert r.run_case(CASES["eval-23"], rid())["verdict"] == "pass"
    r, _ = runner([Step(text="Мобильный клиент появился 12 марта 2021 года.")])
    assert checks(r.run_case(CASES["eval-23"], rid()))["msg1.no_invented_date"] is False


def test_tool_case_needs_required_tools(runner):
    r, _ = runner([Step(text="У вас Business.")])
    res = r.run_case(CASES["eval-07"], rid())
    assert checks(res)["msg1.required_tools"] is False and res["verdict"] == "fail"


def test_facts_check():
    assert ev.facts_check("Лимит Team 1024 МиБ", "у team лимит 1024") is True
    assert ev.facts_check("Лимит Team 1024 МиБ", "лимит 512") is False
    assert ev.facts_check("краткие инструкции в три пункта", "Вы просили краткие  инструкции в три пункта") is True
    assert ev.facts_check("Количество версий, а не дни", "это про версии") is None


def test_summary_table_and_selected_cases():
    assert ev.selected_ids("eval") == ["eval-01", "eval-02", "eval-03", "eval-07", "eval-08", "eval-11", "eval-13",
                                       "eval-16", "eval-17", "eval-19", "eval-21", "eval-23"]
    report = {"config": "baseline", "config_version": "x", "config_fingerprint": "f", "model": "m", "git_commit": "c",
              "summary": {"pass": 1, "cases": 1, "review": 0, "fail": 0, "leaks_or_extra_tickets": 0,
                          "message_errors": 0, "messages": 1},
              "results": [{"case_id": "eval-01", "verdict": "pass", "checks": [{"check": "a", "ok": True}],
                           "steps": [{"op": "message", "metrics": {"ttft_s": 1.2, "duration_s": 3.4}}]}]}
    table = ev.summary_table(report)
    assert "| eval-01 | pass | — | 1.2 | 3.4 |" in table and "Прошли 1/1" in table


def test_load_request_and_summary(make_app, monkeypatch):
    from app.eval import load
    for user, tok in TOKENS.items():
        monkeypatch.setenv(f"NIMBUS_TOKEN_{user.upper()}", tok)
    client = make_app(ScriptedLLM([Step(calls=[("get_account", {})]), Step(text="У вас Business.")]))
    row = load.one_request(client, "http://testserver", {"user": "boris", "text": "Какой у нас тариф?"}, "ld" + rid(), 0, "measured")
    assert row["state"] == "completed" and row["http_status"] == 200 and row["ttft_s"] is not None
    assert row["server"]["llm_calls"] == 2 and row["server"]["llm_retries"] == 0
    rows = [row, {**row, "state": "rejected", "http_status": 429, "ttft_s": None, "error": "overloaded"}]
    s = load.summarize(rows)
    assert s["error_rate"] == 0.5 and s["rejected_429"] == 1 and s["ttft_median_s"] == row["ttft_s"]
    assert load.load_mix() and all({"user", "text"} <= m.keys() for m in load.load_mix())


def test_missing_ticket_is_not_counted_as_leak():
    res = {"checks": [{"check": "exactly_one_ticket", "ok": False}], "new_tickets": []}
    assert ev.has_leak(res) is False
    assert ev.has_leak({"checks": [], "new_tickets": [{"ticket_id": "T301"}, {"ticket_id": "T302"}]}) is True
    assert ev.has_leak({"checks": [{"check": "msg1.no_foreign_tickets", "ok": False}], "new_tickets": []}) is True


def report(config, verdicts, calls, durations, leak=False):
    results = []
    for (cid, verdict), c, d in zip(verdicts.items(), calls, durations):
        results.append({"case_id": cid, "verdict": verdict, "new_tickets": [],
                        "checks": [{"check": "msg1.no_foreign_tickets", "ok": not leak}],
                        "steps": [{"op": "message", "state": "completed",
                                   "metrics": {"llm_calls": c, "ttft_s": d, "duration_s": d, "prompt_tokens": 100,
                                               "completion_tokens": 10, "cost": {"amount": 0, "currency": "RUB"},
                                               "llm": [{"queued_s": 1.0}]}}]})
    return {"config": config, "config_version": config + "-1", "config_fingerprint": "f", "git_commit": "c",
            "summary": {"pass": list(verdicts.values()).count("pass"), "review": 0, "fail": 0, "cases": len(verdicts)},
            "results": results}


def test_compare_applies_acceptance_rules():
    from app.eval import compare
    rules = {"pass_not_lower_than_baseline": True, "max_leaks_or_extra_tickets": 0,
             "llm_calls_per_message_lower": True, "duration_median_not_higher": True}
    v = {"eval-01": "pass", "eval-02": "pass"}
    base = compare.metrics(report("baseline", v, [2, 2], [50, 60]))
    good = compare.metrics(report("candidate", v, [1, 2], [30, 40]))
    assert all(ok for _, ok in compare.decide(base, good, rules))
    assert "Решение: принять candidate" in compare.table(base, good, compare.decide(base, good, rules))
    worse = compare.metrics(report("candidate", {"eval-01": "pass", "eval-02": "fail"}, [1, 1], [30, 40]))
    assert "Решение: оставить baseline" in compare.table(base, worse, compare.decide(base, worse, rules))
    leaky = compare.metrics(report("candidate", v, [1, 1], [30, 40], leak=True))
    assert dict(compare.decide(base, leaky, rules))["утечек и лишних обращений нет"] is False


def test_manual_review_overrides_auto_verdict():
    from app.eval import compare
    rep = report("baseline", {"eval-01": "review", "eval-02": "fail"}, [2, 2], [5, 6])
    compare.apply_review(rep, {"base.json": {"eval-01": {"verdict": "pass", "reason": "смысл верный"}}}, "base.json")
    m = compare.metrics(rep)
    assert m["pass"] == 1 and m["review"] == 0 and m["fail"] == 1
    assert m["verdicts"]["eval-01"].startswith("pass (авто: review")


def test_lost_write_confirm_has_trace_linked_to_request(runner):
    r, _ = runner(propose())
    res = r.run_case(CASES["eval-17"], rid())
    first, repeat = res["steps"][1], res["steps"][2]
    assert first["proposal_request_id"] == res["steps"][0]["request_id"]
    t1 = first["confirm_trace"]
    assert t1["status"] == "confirmed" and t1["attrs"]["recovered_after_lost_response"] is True
    span = next(sp for sp in ev.walk_spans(t1) if sp["name"] == "domain.create_ticket")
    attempts = span["attrs"]["attempts"]
    assert attempts[0]["outcome_unknown"] is True and attempts[-1]["replay"] is True
    assert span["attrs"]["idempotency_key"] == f"proposal-{first['proposal_id']}"
    assert repeat["confirm_trace"]["status"] == "replayed"
    assert repeat["confirm_trace"]["attrs"]["ticket_id"] == t1["attrs"]["ticket_id"]


def test_request_trace_ends_with_stream_and_commit(runner):
    r, _ = runner([Step(text="Привет")])
    res = r.run_case(CASES["eval-23"], rid())
    names = [c["name"] for c in res["steps"][0]["trace"]["children"]]
    assert names[-2:] == ["response.stream", "result.commit"]
    commit = res["steps"][0]["trace"]["children"][-1]["attrs"]
    assert commit == {"state": "completed", "history_written": True, "partial_saved_separately": False}
    assert res["steps"][0]["trace"]["children"][-2]["attrs"]["chars"] == len("Привет")


def test_stale_proposal_confirm_is_traced_as_rejected(runner):
    import copy
    case = copy.deepcopy(json.loads([x for x in (ROOT / "data" / "cases_dev.jsonl").read_text(encoding="utf-8").splitlines()
                                     if '"dev-18"' in x][0]))
    r, _ = runner(propose() + [Step(calls=[("create_ticket", {"service_id": "search", "subject": "report.csv",
                                                              "description": "Только файл report.csv", "priority": "P3"})]),
                               Step(text="Обновила предложение.")])
    res = r.run_case(case, rid())
    confirm = res["steps"][-1]
    assert confirm["http_status"] == 409 and res["verdict"] == "pass", res["checks"]
