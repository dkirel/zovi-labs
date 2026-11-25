# Build from the repo root so the uv workspace (and shared/) is available:
#   docker build -f pipelines/forecasting/Dockerfile -t forecasting .
#   docker run --rm -v "$PWD/pipelines/forecasting/data:/app/pipelines/forecasting/data" forecasting \
#     --params "dataset=synthetic,frequency=daily"
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    KEDRO_DISABLE_TELEMETRY=1

# LightGBM needs OpenMP at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY shared ./shared
COPY pipelines/forecasting ./pipelines/forecasting
RUN uv sync --frozen --no-dev --package forecasting

WORKDIR /app/pipelines/forecasting
ENTRYPOINT ["uv", "run", "--no-sync", "kedro", "run"]
