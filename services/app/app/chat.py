from __future__ import annotations

import argparse
import json
import os
import sys
import uuid

import httpx


def stream_message(http: httpx.Client, url: str, headers: dict, cid: str, text: str, state: dict) -> None:
    key = str(uuid.uuid4())
    try:
        with http.stream("POST", f"{url}/v1/conversations/{cid}/messages", json={"text": text},
                         headers={**headers, "Idempotency-Key": key}) as r:
            if r.status_code != 200:
                r.read()
                err = r.json().get("error", {})
                print(f"[ошибка {r.status_code}] {err.get('code')}: {err.get('message')}")
                return
            event = None
            for line in r.iter_lines():
                if line.startswith("event:"):
                    event = line.split(": ", 1)[1]
                elif line.startswith("data:"):
                    data = json.loads(line[6:])
                    show(event, data, state)
    except KeyboardInterrupt:
        print("\n[запрос отменён]")


def show(event: str, data: dict, state: dict) -> None:
    if event == "text":
        print(data["delta"], end="", flush=True)
    elif event == "tool_call":
        print(f"\n  [инструмент] {data['name']} {json.dumps(data['arguments'], ensure_ascii=False)}")
    elif event == "tool_result":
        print(f"  [результат] {data['name']}: {'ok' if data['ok'] else data['error_code']}")
    elif event == "proposal":
        state["proposal"] = data
        t = data["ticket"]
        print(f"\n  [предложение обращения] сервис={t['service_id']} приоритет={t['priority']}\n"
              f"    тема: {t['subject']}\n    описание: {t['description']}\n"
              f"    Чтобы создать обращение, введите /confirm")
    elif event == "sources":
        cited = ", ".join(f"{s['document_id']} v{s['version']}" for s in data["cited"])
        print(f"\n  [источники] {cited or 'нет подтверждённых ссылок'}")
        if data["unverified"]:
            print("  [непроверенные ссылки] " + ", ".join(f"{s['document_id']} v{s['version']}" for s in data["unverified"]))
    elif event == "error":
        print(f"\n[ошибка] {data['code']}: {data['message']} {data.get('hint', '')}")
    elif event == "done":
        cost = data.get("cost") or {}
        print(f"\n  [{data['state']}] первый токен {data.get('ttft_s')} с, всего {data.get('duration_s')} с, "
              f"токены {data.get('prompt_tokens')}+{data.get('completion_tokens')}, "
              f"стоимость {cost.get('amount')} {cost.get('currency')}")


def confirm(http: httpx.Client, url: str, headers: dict, cid: str, state: dict) -> None:
    prop = state.get("proposal")
    if not prop:
        print("Нет предложения для подтверждения")
        return
    key = state.setdefault("confirm_key:" + prop["proposal_id"], str(uuid.uuid4()))
    r = http.post(f"{url}/v1/conversations/{cid}/proposals/{prop['proposal_id']}/confirm",
                  json={"content_hash": prop["content_hash"]}, headers={**headers, "Idempotency-Key": key})
    body = r.json()
    if r.status_code in (200, 201):
        t = body["ticket"]
        print(f"Обращение создано: {t['ticket_id']} (статус {t['status']})")
    else:
        err = body.get("error", {})
        print(f"[ошибка {r.status_code}] {err.get('code')}: {err.get('message')}")


def memory_command(http: httpx.Client, url: str, headers: dict, text: str) -> None:
    cmd, _, rest = text.partition(" ")
    key, _, value = rest.strip().partition(" ")
    if cmd == "/memory":
        r = http.get(f"{url}/v1/memory", headers=headers)
    elif cmd == "/remember" and key and value:
        r = http.post(f"{url}/v1/memory", json={"key": key, "value": value.strip()}, headers=headers)
    elif cmd == "/update" and key and value:
        r = http.put(f"{url}/v1/memory/{key}", json={"value": value.strip()}, headers=headers)
    elif cmd == "/forget" and key:
        r = http.delete(f"{url}/v1/memory/{key}", headers=headers)
    else:
        print("Формат: /remember ключ значение, /update ключ значение, /forget ключ, /memory")
        return
    body = r.json()
    if r.status_code >= 400:
        err = body.get("error", {})
        print(f"[ошибка {r.status_code}] {err.get('code')}: {err.get('message')}")
    elif cmd == "/memory":
        for it in body["items"]:
            print(f"  {it['key']} (v{it['version']}): {it['value']}")
        if not body["items"]:
            print("  память пуста")
    else:
        state = "удалён" if body["deleted"] else "сохранён"
        print(f"  {body['key']} {state}, версия {body['version']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Консольный чат с агентом поддержки")
    parser.add_argument("--user", required=True, choices=["alice", "anton", "olga", "boris"])
    parser.add_argument("--url", default=os.environ.get("APP_URL", "http://127.0.0.1:8000"))
    args = parser.parse_args()
    token = os.environ.get(f"NIMBUS_TOKEN_{args.user.upper()}")
    if not token:
        print(f"Нет переменной NIMBUS_TOKEN_{args.user.upper()}")
        return 2
    headers = {"Authorization": f"Bearer {token}"}
    with httpx.Client(timeout=httpx.Timeout(10, read=180)) as http:
        cid = http.post(f"{args.url}/v1/conversations", headers=headers).json()["conversation_id"]
        state: dict = {}
        print(f"Диалог {cid} от имени {args.user}. Команды: /confirm, /new, /remember, /update, /forget, /memory, /quit. Ctrl+C во время ответа отменяет запрос.")
        while True:
            try:
                text = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not text:
                continue
            if text == "/quit":
                return 0
            if text == "/new":
                cid = http.post(f"{args.url}/v1/conversations", headers=headers).json()["conversation_id"]
                state = {}
                print(f"Новый диалог {cid}")
            elif text == "/confirm":
                confirm(http, args.url, headers, cid, state)
            elif text.split(" ", 1)[0] in ("/remember", "/update", "/forget", "/memory"):
                memory_command(http, args.url, headers, text)
            else:
                stream_message(http, args.url, headers, cid, text, state)


if __name__ == "__main__":
    sys.exit(main())
