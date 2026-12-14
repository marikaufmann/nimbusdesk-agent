from __future__ import annotations

import json
from itertools import groupby


def messages_chars(messages: list[dict]) -> int:
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)


def trace_messages(messages: list[dict], memory_block: str) -> list[dict]:
    out = [dict(m) for m in messages]
    if memory_block and out and out[0]["role"] == "system":
        out[0]["content"] = out[0]["content"].replace(
            memory_block, f"[заметки пользователя скрыты в трассе, символов: {len(memory_block)}]")
    return out


def history_turns(rows: list[dict]) -> list[list[dict]]:
    turns = []
    for _, group in groupby(rows, key=lambda r: str(r["request_id"])):
        items = [{"role": r["role"], "content": r["content"]} for r in group]
        if len(items) == 2 and items[0]["role"] == "user" and items[1]["role"] == "assistant":
            turns.append(items)
    return turns


def build_messages(system: str, memory_block: str, rows: list[dict], user_text: str, *,
                   max_chars: int, max_turns: int, history_share: float = 0.35) -> tuple[list[dict], dict]:
    system_msg = {"role": "system", "content": system + (("\n\n" + memory_block) if memory_block else "")}
    user_msg = {"role": "user", "content": user_text}
    all_turns = history_turns(rows)
    turns = all_turns[-max_turns:]
    history_budget = int(max_chars * history_share)
    while turns and messages_chars([m for t in turns for m in t]) > history_budget:
        turns.pop(0)
    kept = [m for t in turns for m in t]
    info = {"history_turns_available": len(all_turns), "history_turns_used": len(turns),
            "history_turns_dropped": len(all_turns) - len(turns)}
    return [system_msg, *kept, user_msg], info
