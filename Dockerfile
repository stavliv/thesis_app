FROM python:3.12-slim

# Get the uv binary from Astral's official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy dependency files first — Docker layer caching means this layer
# only rebuilds when pyproject.toml/uv.lock change, not on every code edit
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Now copy app code and weights
COPY app/ ./app/
COPY weights/ ./weights/

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]