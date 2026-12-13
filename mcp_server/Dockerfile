# MCP server (stdio). Build from the project root:
#   docker compose build mcp
FROM python:3.11-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-api.txt requirements-mcp.txt ./
RUN pip install --no-cache-dir -r requirements-mcp.txt

# Editable install so the project root is /app: data/ and reports/ are mounted there.
COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir --no-deps -e .
COPY api/ api/
COPY mcp_server/ mcp_server/

ENV MLFLOW_TRACKING_URI=http://mlflow:5000 \
    PYTHONUNBUFFERED=1

CMD ["python", "-m", "mcp_server.server"]
