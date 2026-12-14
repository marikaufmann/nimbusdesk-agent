SHELL := /bin/bash
COMPOSE := docker compose
K ?= 3
CONFIG ?= baseline
SPLIT ?= eval
CONCURRENCY ?= 1
REQUESTS ?= 10
STAMP := $(shell date +%Y%m%d-%H%M%S)
GIT_COMMIT := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)$(shell git diff --quiet HEAD 2>/dev/null || echo -dirty)
RUNNER = GIT_COMMIT=$(GIT_COMMIT) $(COMPOSE) --profile tools run --rm -T runner

.PHONY: env up down health seed reindex kb-search eval-retrieval runner-image eval eval-summary compare load chat llm-check test release-check validate-data clean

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
	$(COMPOSE) exec -T -e CONFIG=$(CONFIG) app python -m app.eval.retrieval_eval --k $(K) --show-misses

runner-image: .env
	$(COMPOSE) --profile tools build runner

eval: runner-image
	@mkdir -p results
	$(RUNNER) python -m app.eval.run --config $(CONFIG) --split $(SPLIT) $(if $(CASES),--cases $(CASES),) > results/eval-$(CONFIG)-$(SPLIT)-$(STAMP).json
	@echo "сохранено: results/eval-$(CONFIG)-$(SPLIT)-$(STAMP).json"

eval-summary: runner-image
	$(RUNNER) python -m app.eval.run --summary /srv/$(FILE)

compare: runner-image
	$(RUNNER) python -m app.eval.compare /srv/$(BASE) /srv/$(CAND) $(if $(wildcard results/review.yaml),--review /srv/results/review.yaml,)

load: runner-image
	@mkdir -p results
	$(RUNNER) python -m app.eval.load --config $(CONFIG) --concurrency $(CONCURRENCY) --requests $(REQUESTS) > results/load-$(CONFIG)-c$(CONCURRENCY)-$(STAMP).json
	@echo "сохранено: results/load-$(CONFIG)-c$(CONCURRENCY)-$(STAMP).json"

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

release-check: test

down: .env
	$(COMPOSE) down

clean: .env
	$(COMPOSE) down -v --remove-orphans
