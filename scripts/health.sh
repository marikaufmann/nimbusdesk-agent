#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
fail=0
check() {
  if eval "$2" >/dev/null 2>&1; then printf "  [ OK ] %s\n" "$1"; else printf "  [FAIL] %s\n" "$1"; fail=1; fi
}
echo "Обязательные зависимости:"
check "PostgreSQL"                    "docker compose exec -T postgres pg_isready -U ${POSTGRES_USER:-nimbus}"
check "Qdrant (:6333)"                "curl -fsS http://127.0.0.1:6333/readyz"
check "Jaeger UI (:16686)"            "curl -fsS http://127.0.0.1:16686/"
check "Сервис NimbusDesk (:8001)"     "curl -fsS http://127.0.0.1:8001/healthz"
check "NimbusDesk: токен alice работает" \
      "curl -fsS -H 'Authorization: Bearer ${NIMBUS_TOKEN_ALICE:-}' http://127.0.0.1:8001/v1/account"
check "Приложение (:8000) и его зависимости" "curl -fsS http://127.0.0.1:8000/readyz"
echo "LLM (необязательная зависимость):"
if [ -z "${LLM_BASE_URL:-}" ] || [ -z "${LLM_API_KEY:-}" ]; then
  echo "  [ -- ] не настроена (LLM_BASE_URL / LLM_API_KEY пусты в .env)"
else
  if curl -fsS -m 10 -H "Authorization: Bearer ${LLM_API_KEY}" "${LLM_BASE_URL%/}/models" >/dev/null 2>&1; then
    echo "  [ OK ] ${LLM_BASE_URL}"
  else
    echo "  [WARN] ${LLM_BASE_URL} недоступна (проверьте ключ и адрес)"
  fi
fi
exit $fail
