FROM python:3.12.8-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv
COPY services/domain/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY services/domain/app ./app

FROM base AS test
COPY services/domain/requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY services/domain/tests ./tests
COPY data ./data
ENV NIMBUS_REPO_ROOT=/srv PYTHONPATH=/srv
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"]

FROM base AS runtime
ENV NIMBUS_STATE_FILE=/app/data/service_state.json NIMBUS_DB_PATH=/data/domain.sqlite
RUN useradd -r -u 10001 nimbus && mkdir -p /data && chown nimbus /data
USER nimbus
EXPOSE 8001
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
