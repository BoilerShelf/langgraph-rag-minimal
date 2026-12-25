FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
# EXTRAS is empty by default. For another provider build with: --build-arg EXTRAS="--extra google"
ARG EXTRAS=""
RUN uv sync --frozen --no-dev $EXTRAS
COPY . .
EXPOSE 8000
CMD ["uv", "run", "--no-dev", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
