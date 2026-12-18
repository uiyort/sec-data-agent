# Week 14: the data agent's API in a container. Build and run commands: docs/units/week14/exercises.md, 3.1.

# ---------- stage 1: install everything into /app/.venv ----------
FROM ghcr.io/astral-sh/uv:0.13.10-python3.12-trixie-slim AS builder
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1 UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Dependencies first: they change rarely, so an edit in src/ reuses this layer (1.2)
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project

# Then our own code. --no-editable: it is copied into .venv, so .venv is all the next stage needs
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-editable

# ---------- stage 2: what actually ships: no uv, no source folder ----------
FROM python:3.12-slim-trixie
WORKDIR /app

# Not root. The code stays owned by root, so the process cannot change it; logs/ is the only folder it can write.
# A new volume mounted on /app/logs takes over this folder's owner.
RUN useradd --system --uid 999 --create-home agent && mkdir logs && chown agent logs

COPY --from=builder /app/.venv ./.venv
# Week 16, 1.2: the data goes into the image, because Cloud Run has no disk to mount it from. It is public SEC data
# (280 KB) and only ever read; new data means a new image. Owned by root like the code, so the process cannot change it.
COPY data/fsds.db ./data/fsds.db
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1

# 2.1 ②: the audit record needs the code version, and there is no git in here. No version, no image.
ARG CODE_VERSION
RUN test -n "$CODE_VERSION" || (echo "pass --build-arg CODE_VERSION=<commit>" && exit 1)
ENV AGENT_CODE_VERSION=$CODE_VERSION

USER agent
EXPOSE 8000
# Checks the settings, then starts uvicorn
CMD ["python", "-m", "agent.serve"]
