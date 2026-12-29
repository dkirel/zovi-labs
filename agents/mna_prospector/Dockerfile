# Build from the repo root so the uv workspace (shared/ and agents/common/) is available:
#   docker build -f agents/mna_prospector/Dockerfile -t prospector .
# .env, agents/conf/local/ and the data folder are not in the image. deploy/docker-compose.yml
# passes them in.
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY shared ./shared
COPY agents/common ./agents/common
COPY agents/conf ./agents/conf
COPY agents/mna_prospector ./agents/mna_prospector
RUN uv sync --frozen --no-dev --package prospector

ENTRYPOINT ["uv", "run", "--no-sync", "prospector"]
