FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Create non-root user and data directory
RUN addgroup --system --gid 10001 ggmate \
    && adduser --system --uid 10001 --ingroup ggmate --home /app ggmate

COPY pyproject.toml README.md ./
COPY src ./src
COPY config.example.yaml ./config.example.yaml

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && mkdir -p /app/data \
    && chown -R ggmate:ggmate /app

USER ggmate

EXPOSE 8000

ENTRYPOINT ["ggmate"]
