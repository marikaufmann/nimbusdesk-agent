SHELL := /bin/bash
COMPOSE := docker compose
K ?= 3

.PHONY: env up down health seed reindex kb-search eval-retrieval chat llm-check test validate-data clean

.env:
	@python3 scripts/gen_env.py

env: .env

up: .env
	$(COMPOSE) up -d --build --wait --remove-orphans
	@$(MAKE) --no-print-directory seed

seed: .env
	$(COMPOSE) exec -T domain python -m app.seed
	$(COMPOSE) exec -T app python -m app.knowledge.cli ingest

reindex: .env
	$(COMPOSE) exec -T app python -m app.knowledge.cli reindex
	$(COMPOSE) exec -T app python -m app.knowledge.cli reindex-memory

kb-search: .env
	$(COMPOSE) exec -T app python -m app.knowledge.cli search "$(Q)" --user $(WHO)

eval-retrieval: .env
	$(COMPOSE) exec -T -e CONFIG=$(or $(CONFIG),baseline) app python -m app.eval.retrieval_eval --k $(K) --show-misses

chat: .env
	$(COMPOSE) exec app python -m app.chat --user $(or $(WHO),alice)

llm-check: .env
	$(COMPOSE) exec -T app python -m app.llm_check

health: .env
	@./scripts/health.sh

test: .env
	docker build -f services/domain/Dockerfile --target test -t nimbusdesk-domain-test .
	docker run --rm nimbusdesk-domain-test
	$(COMPOSE) --profile test run --rm --build app-test

validate-data:
	python3 tools/validate_data.py

down: .env
	$(COMPOSE) down

clean: .env
	$(COMPOSE) down -v --remove-orphans
