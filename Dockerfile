FROM node:22-slim AS frontend-builder

RUN corepack enable && corepack prepare pnpm@12.29.0 --activate

WORKDIR /app/frontend
COPY frontend/package.json frontend/pnpm-lock.yaml frontend/pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile --allow-build=esbuild --allow-build=@tailwindcss/oxide

COPY frontend/ ./
RUN pnpm build

FROM python:3.12.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin/:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv venv --python 3.12.11 && uv sync --frozen --no-dev

COPY . .
COPY --from=frontend-builder /app/frontend/build/client ./frontend/build/client

EXPOSE 8086

CMD ["uv", "run", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8086"]
