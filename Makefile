.PHONY: lint test test-acceptance test-local-docker docker-up-local docker-down-local acceptance-matrix

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
COMPOSE_LOCAL = docker compose -f docker-compose.yml -f docker-compose.local-test.yml --profile pg --profile obs

lint:
	$(RUFF) check packages agents interface scripts tests
	$(PYTHON) scripts/ci_checks.py docs-lint

test:
	$(PYTEST) -q

test-acceptance:
	$(PYTEST) -m acceptance -v tests/
	$(PYTEST) -v tests/test_acceptance_matrix.py

docker-up-local:
	$(COMPOSE_LOCAL) up -d --build --wait

docker-down-local:
	$(COMPOSE_LOCAL) down

test-local-docker: docker-up-local
	EVAL_TEST_PG_DSN="postgresql://eval_user:replace-with-strong-postgres-password@127.0.0.1:5433/eval_platform" \
	EVAL_TEST_GATEWAY_URL="http://127.0.0.1:18000" \
	$(PYTEST) -o addopts="" -m local_docker -v tests/integration/test_local_docker_postgres.py ; \
	status=$$?; $(COMPOSE_LOCAL) down; exit $$status

acceptance-matrix:
	$(PYTHON) scripts/generate_acceptance_matrix.py
