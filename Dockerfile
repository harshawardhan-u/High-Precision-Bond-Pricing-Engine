# syntax=docker/dockerfile:1
# Reproducible build: pinned interpreter image + fully pinned transitive lock.
# The test stage gates the runtime image: if any invariant test fails, the
# image cannot be built.

FROM python:3.12.10-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src
WORKDIR /app
COPY requirements.lock ./
RUN pip install --no-deps -r requirements.lock
COPY pyproject.toml ./
COPY src ./src
COPY data ./data

FROM base AS test
COPY tests ./tests
RUN python -m pytest && touch /tmp/tests-passed

FROM base AS runtime
COPY --from=test /tmp/tests-passed /tmp/tests-passed
RUN useradd --create-home --uid 10001 app && mkdir -p /app/out && chown -R app /app
USER app
EXPOSE 8000
ENTRYPOINT ["python", "-m", "bondengine"]
CMD ["demo"]
