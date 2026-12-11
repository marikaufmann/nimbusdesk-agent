FROM python:3.12.8-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 NIMBUS_REPO_ROOT=/srv \
    FASTEMBED_CACHE_PATH=/cache PYTHONPATH=/srv
WORKDIR /srv
COPY services/app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY services/app/app ./app
COPY config ./config

FROM base AS test
COPY services/app/requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY services/app/tests ./tests
COPY data ./data
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"]

FROM base AS runtime
ENV HOME=/cache HF_HOME=/cache/huggingface
RUN useradd -r -u 10002 -d /cache nimbus && mkdir -p /cache && chown nimbus /cache
USER nimbus
EXPOSE 8000
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
