from __future__ import annotations

import json
import sys
import time

from .llm import ChatClient, LLMError
from .runtime import CancelToken, Deadline
from .settings import llm_env, load_config
from .tools import openai_tools


def main() -> int:
    base, key, model = llm_env()
    missing = [n for n, v in (("LLM_BASE_URL", base), ("LLM_API_KEY", key), ("LLM_MODEL", model)) if not v]
    if missing:
        print(f"Не заполнено в .env: {', '.join(missing)}")
        return 2
    cfg = load_config()
    client = ChatClient(base, key, model, connect_timeout=float(cfg.llm.get("connect_timeout_s", 5)),
                        read_timeout=float(cfg.llm.get("read_timeout_s", 60)),
                        strip_think=bool(cfg.llm.get("strip_think", True)))
    extra = cfg.llm.get("extra_body") or {}
    print(f"Адрес: {base}\nМодель: {model}\n")
    failed = False

    def ask(messages, tools, max_tokens):
        pieces: list[str] = []
        stamps: list[float] = []
        started = time.monotonic()

        def on_text(p: str) -> None:
            stamps.append(time.monotonic() - started)
            pieces.append(p)
        res = client.complete(messages, tools, max_tokens=max_tokens, temperature=0.0, extra_body=extra,
                              on_text=on_text, cancel=CancelToken(), deadline=Deadline(120), max_retries=1)
        return res, pieces, stamps

    print("1. Обычный ответ и потоковая выдача")
    try:
        res, pieces, stamps = ask([{"role": "user", "content": "Ответь одним коротким предложением: что такое облако?"}],
                                  None, 600)
        print(f"   ответ: {res.text.strip()[:200]!r}")
        print(f"   частей потока: {len(pieces)}, первое слово через {res.ttft_s and round(res.ttft_s, 2)} с, "
              f"всего {round(res.duration_s, 2)} с, попыток: {res.attempts}")
        print(f"   токены: вход {res.usage.prompt_tokens}, выход {res.usage.completion_tokens}"
              f"{' (оценка, провайдер не прислал usage)' if res.usage.estimated else ''}")
        print(f"   рассуждения отдельным полем: {res.reasoning_chars} символов")
        if not res.text.strip():
            print("   ПРОБЛЕМА: пустой ответ. Возможно, модель потратила все токены на рассуждения.")
            failed = True
        elif len(pieces) < 2:
            print("   ВНИМАНИЕ: ответ пришёл одним куском, потоковая выдача могла не включиться")
    except LLMError as e:
        print(f"   ОШИБКА {e.code}: {e}")
        failed = True

    print("\n2. Вызов инструмента")
    try:
        tools = openai_tools(["get_service_status"])
        res, pieces, _ = ask([{"role": "user", "content": "Проверь состояние сервиса upload."}], tools, 800)
        if not res.tool_calls:
            print(f"   ПРОБЛЕМА: модель не вызвала инструмент. Ответ: {res.text.strip()[:200]!r}")
            failed = True
        else:
            call = res.tool_calls[0]
            try:
                args = json.loads(call.arguments)
            except json.JSONDecodeError:
                args = None
            good = call.name == "get_service_status" and isinstance(args, dict) and args.get("service_id") == "upload"
            print(f"   вызов: {call.name}({call.arguments}) — {'верно' if good else 'НЕВЕРНО'}")
            failed = failed or not good
    except LLMError as e:
        print(f"   ОШИБКА {e.code}: {e}")
        failed = True

    print("\nИтог:", "есть проблемы, пришлите вывод разработчику" if failed else "модель подходит")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
