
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

RUN printf '#!/bin/bash\nexec uv run streamlit run app.py --server.headless=true --server.port 8086 --server.address 0.0.0.0 --server.fileWatcherType none --browser.gatherUsageStats=false --logger.level=info\n' > /app/start.sh && chmod +x /app/start.sh

COPY . .

EXPOSE 8086

CMD ["/app/start.sh"]