from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from .context import build_messages, messages_chars, trace_messages
from .domain_client import DomainClient
from .knowledge.index import KnowledgeIndex
from .knowledge.models import TrustedContext
from .llm import LLMError, ToolCallReq
from .runtime import Cancelled, CancelToken, Deadline, DeadlineExceeded
from .settings import AgentConfig
from .storage import Storage
from .tools import ToolContext, openai_tools, run_tool
from .trace import Trace

log = logging.getLogger("nimbus.agent")

CITATION_RE = re.compile(r"\[([A-Za-z0-9_\-]+)\s+v(\d+)\]")

LIMIT_TEXTS = {
    "max_steps": "Остановлено: достигнут лимит шагов агента. Уточните вопрос или подготовьте обращение в поддержку.",
    "max_tool_calls": "Остановлено: достигнут лимит вызовов инструментов на один запрос. Уточните вопрос.",
    "repeated_tool_call": "Остановлено: агент начал повторять один и тот же вызов инструмента. Уточните вопрос.",
    "context_budget": "Остановлено: не хватает места в контексте для безопасного ответа. Задайте вопрос короче.",
    "request_deadline": "Остановлено: истекло время, отведённое на запрос. Повторите запрос.",
}

Emit = Callable[[str, dict], None]


@dataclass
class RequestScope:
    identity: TrustedContext
    token: str
    namespace: str
    conversation_id: str
    request_id: str
    user_text: str
    history: list[dict]
    started: float


@dataclass
class RunResult:
    state: str
    text: str = ""
    stop_reason: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    partial: bool = False
    metrics: dict = field(default_factory=dict)
    trace: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)


def _clean_arguments(raw: str) -> str:
    try:
        json.loads(raw)
        return raw
    except (json.JSONDecodeError, TypeError):
        return "{}"


class Agent:
    def __init__(self, cfg: AgentConfig, llm, index: KnowledgeIndex, domain: DomainClient,
                 storage: Storage, memory=None):
        self.cfg = cfg
        self.llm = llm
        self.index = index
        self.domain = domain
        self.storage = storage
        self.memory = memory
        self.system_prompt = cfg.prompt_text()
        self.allowed = list(cfg.tools.get("allowed") or [])
        self.tool_schemas = openai_tools(self.allowed or None)

    def _cost(self, prompt_tokens: int, completion_tokens: int) -> dict:
        p = self.cfg.pricing
        amount = (prompt_tokens * float(p.get("input_per_1m_tokens", 0)) +
                  completion_tokens * float(p.get("output_per_1m_tokens", 0))) / 1_000_000
        return {"currency": p.get("currency", ""), "amount": round(amount, 6), "source": p.get("source", ""),
                "checked": p.get("checked", "")}

    def run(self, scope: RequestScope, emit: Emit, cancel: CancelToken) -> RunResult:
        cfg, limits = self.cfg, self.cfg.limits
        trace = Trace("agent.request", request_id=scope.request_id, conversation_id=scope.conversation_id,
                      user_id=scope.identity.user_id, tenant_id=scope.identity.tenant_id,
                      config_version=cfg.version, config_fingerprint=cfg.fingerprint(),
                      prompt_version=cfg.prompt_version)
        deadline = Deadline(float(limits.get("request_deadline_s", 120)))
        visible: list[str] = []
        state = {"first_text": None}
        metrics = {"llm_calls": 0, "tool_calls": 0, "steps": 0, "prompt_tokens": 0, "completion_tokens": 0,
                   "tokens_estimated": False, "llm_retries": 0, "llm": [], "tools": []}

        def on_text(piece: str) -> None:
            if state["first_text"] is None and piece.strip():
                state["first_text"] = time.perf_counter() - scope.started
            visible.append(piece)
            emit("text", {"delta": piece})

        def finish(state_name: str, **kw) -> RunResult:
            metrics["duration_s"] = round(time.perf_counter() - scope.started, 4)
            metrics["ttft_s"] = round(state["first_text"], 4) if state["first_text"] is not None else None
            metrics["cost"] = self._cost(metrics["prompt_tokens"], metrics["completion_tokens"])
            metrics["stop_reason"] = kw.get("stop_reason")
            text = "".join(visible)
            retrieved = kw.pop("retrieved", set())
            cited, unverified = [], []
            for doc, ver in dict.fromkeys(CITATION_RE.findall(text)):
                (cited if (doc, int(ver)) in retrieved else unverified).append({"document_id": doc, "version": int(ver)})
            sources = {"cited": cited, "unverified": unverified,
                       "retrieved": [{"document_id": d, "version": v} for d, v in sorted(retrieved)]}
            root = trace.finish(state_name, stop_reason=kw.get("stop_reason"), error_code=kw.get("error_code"))
            return RunResult(state=state_name, text=text, metrics=metrics, trace=root, sources=sources, **kw)

        retrieved: set[tuple[str, int]] = set()
        try:
            with trace.span("context.build") as sp:
                memory_block, memory_info = ("", {})
                if self.memory is not None:
                    memory_block, memory_info = self.memory.context_block(
                        scope.namespace, scope.identity, scope.user_text, trace)
                messages, hist_info = build_messages(
                    self.system_prompt, memory_block, scope.history, scope.user_text,
                    max_chars=int(limits.get("max_context_chars", 32000)),
                    max_turns=int(limits.get("history_turns", 6)))
                sp["attrs"].update(hist_info)
                sp["attrs"]["memory"] = memory_info
                sp["attrs"]["context_chars"] = messages_chars(messages)

            calls_seen: Counter = Counter()
            max_steps = int(limits.get("max_steps", 6))
            max_tool_calls = int(limits.get("max_tool_calls", 6))
            max_repeat = int(limits.get("max_repeat_calls", 2))
            max_context = int(limits.get("max_context_chars", 32000))

            def limit(reason: str) -> RunResult:
                note = LIMIT_TEXTS[reason]
                if visible:
                    on_text("\n\n")
                on_text(note)
                trace.event("limit", reason=reason)
                return finish("limit_reached", stop_reason=reason, retrieved=retrieved)

            def execute(call: ToolCallReq, prefetch: bool = False) -> RunResult | None:
                cancel.check()
                deadline.check()
                if metrics["tool_calls"] >= max_tool_calls:
                    return limit("max_tool_calls")
                key = (call.name, json.dumps(_safe_json(call.arguments), sort_keys=True, ensure_ascii=False))
                calls_seen[key] += 1
                if calls_seen[key] > max_repeat:
                    return limit("repeated_tool_call")
                metrics["tool_calls"] += 1
                emit("tool_call", {"name": call.name, "call_id": call.id, "prefetch": prefetch,
                                   "arguments": _safe_json(call.arguments)})
                budget = min(int(limits.get("max_tool_result_chars", 3500)),
                             max_context - messages_chars(messages) - 1500)
                tctx = ToolContext(
                    identity=scope.identity, token=scope.token, namespace=scope.namespace,
                    conversation_id=scope.conversation_id, request_id=scope.request_id,
                    deadline=deadline, cancel=cancel, index=self.index, domain=self.domain,
                    storage=self.storage, top_k=int(cfg.retrieval.get("top_k", 5)),
                    result_char_budget=max(budget, 600))
                t0 = time.perf_counter()
                with trace.span(f"tool.{call.name}", arguments=call.arguments, prefetch=prefetch) as tsp:
                    outcome = run_tool(call.name, call.arguments, tctx, self.allowed or None)
                    tsp["attrs"].update(ok=outcome.ok, error_code=outcome.error_code,
                                        ignored_arguments=outcome.ignored_args, result=outcome.content)
                    if outcome.trace:
                        tsp["attrs"]["search"] = outcome.trace
                    if not outcome.ok:
                        tsp["status"] = "error"
                dur = round((time.perf_counter() - t0) * 1000, 1)
                metrics["tools"].append({"name": call.name, "ok": outcome.ok, "prefetch": prefetch,
                                         "error_code": outcome.error_code, "duration_ms": dur})
                for h in outcome.hits:
                    retrieved.add((h["document_id"], h["version"]))
                emit("tool_result", {"name": call.name, "call_id": call.id, "ok": outcome.ok,
                                     "error_code": outcome.error_code, "duration_ms": dur,
                                     "found": len(outcome.hits) if call.name == "search_knowledge" else None})
                if outcome.proposal is not None:
                    emit("proposal", outcome.proposal.public())
                messages.append({"role": "tool", "tool_call_id": call.id, "content": outcome.as_message()})
                return None

            if cfg.retrieval.get("prefetch"):
                call = ToolCallReq("prefetch_0", "search_knowledge",
                                   json.dumps({"query": scope.user_text[:300]}, ensure_ascii=False))
                messages.append({"role": "assistant", "content": None, "tool_calls": [
                    {"id": call.id, "type": "function",
                     "function": {"name": call.name, "arguments": call.arguments}}]})
                stop = execute(call, prefetch=True)
                if stop is not None:
                    return stop

            while True:
                cancel.check()
                deadline.check()
                if metrics["steps"] >= max_steps:
                    return limit("max_steps")
                if messages_chars(messages) > max_context:
                    return limit("context_budget")
                metrics["steps"] += 1
                step = metrics["steps"]
                if step > 1 and visible and not "".join(visible).endswith("\n"):
                    on_text("\n\n")
                emit("status", {"stage": "llm_call", "step": step})
                with trace.span("llm.call", step=step, model=getattr(self.llm, "model", "unknown"),
                                prompt_version=cfg.prompt_version, temperature=cfg.llm.get("temperature", 0.0),
                                max_tokens=cfg.llm.get("max_output_tokens", 700),
                                input_messages=trace_messages(messages, memory_block)) as sp:
                    try:
                        res = self.llm.complete(
                            messages, self.tool_schemas, max_tokens=int(cfg.llm.get("max_output_tokens", 700)),
                            temperature=float(cfg.llm.get("temperature", 0.0)),
                            extra_body=cfg.llm.get("extra_body") or {}, on_text=on_text, cancel=cancel,
                            deadline=deadline, max_retries=int(cfg.llm.get("max_retries", 2)))
                    except LLMError as e:
                        metrics["llm_retries"] += len(e.retries)
                        sp["attrs"].update(error=e.code, attempts=e.attempts, retries=e.retries)
                        raise
                    metrics["llm_calls"] += 1
                    metrics["llm_retries"] += len(res.retries)
                    metrics["prompt_tokens"] += res.usage.prompt_tokens
                    metrics["completion_tokens"] += res.usage.completion_tokens
                    metrics["tokens_estimated"] = metrics["tokens_estimated"] or res.usage.estimated
                    metrics["llm"].append({
                        "step": step, "ttft_s": round(res.ttft_s, 4) if res.ttft_s is not None else None,
                        "duration_s": round(res.duration_s, 4), "prompt_tokens": res.usage.prompt_tokens,
                        "completion_tokens": res.usage.completion_tokens, "attempts": res.attempts,
                        "finish_reason": res.finish_reason, "reasoning_chars": res.reasoning_chars,
                        "queued_s": res.queued_s})
                    sp["attrs"].update(
                        prompt_tokens=res.usage.prompt_tokens, completion_tokens=res.usage.completion_tokens,
                        tokens_estimated=res.usage.estimated, attempts=res.attempts, retries=res.retries,
                        queued_s=res.queued_s, finish_reason=res.finish_reason, ttft_s=res.ttft_s, output_text=res.text,
                        tool_calls=[{"name": c.name, "arguments": c.arguments} for c in res.tool_calls],
                        cost=self._cost(res.usage.prompt_tokens, res.usage.completion_tokens))

                if not res.tool_calls:
                    if not "".join(visible).strip():
                        return finish("failed", error_code="empty_response",
                                      error_message="Модель вернула пустой ответ", retrieved=retrieved)
                    return finish("completed", retrieved=retrieved)

                messages.append({
                    "role": "assistant", "content": res.text or None,
                    "tool_calls": [{"id": c.id, "type": "function",
                                    "function": {"name": c.name, "arguments": _clean_arguments(c.arguments)}}
                                   for c in res.tool_calls]})
                for call in res.tool_calls:
                    stop = execute(call)
                    if stop is not None:
                        return stop
        except Cancelled:
            return finish("cancelled", stop_reason="client_cancelled", partial=bool(visible),
                          retrieved=retrieved)
        except DeadlineExceeded:
            return self._deadline_result(finish, on_text, visible, trace, retrieved)
        except LLMError as e:
            return finish("failed", error_code=e.code, error_message=str(e)[:300], partial=bool(visible),
                          retrieved=retrieved)
        except Exception as e:
            log.exception("agent run failed")
            return finish("failed", error_code="internal_error", error_message=type(e).__name__,
                          partial=bool(visible), retrieved=retrieved)

    @staticmethod
    def _deadline_result(finish, on_text, visible, trace, retrieved) -> RunResult:
        if visible:
            on_text("\n\n")
        on_text(LIMIT_TEXTS["request_deadline"])
        trace.event("limit", reason="request_deadline")
        return finish("limit_reached", stop_reason="request_deadline", retrieved=retrieved)


def _safe_json(raw: str):
    try:
        return json.loads(raw) if raw and raw.strip() else {}
    except json.JSONDecodeError:
        return {"_unparsed": raw[:200]}
