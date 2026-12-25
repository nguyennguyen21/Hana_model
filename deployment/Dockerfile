# syntax=docker/dockerfile:1

FROM rust:slim-bookworm AS builder

WORKDIR /build
# Cargo.toml ở gốc là workspace gồm package `hana` và crate `hana-api`.
COPY Cargo.toml Cargo.lock README.md ./
COPY src ./src
COPY deployment/Cargo.toml ./deployment/Cargo.toml
COPY deployment/src ./deployment/src
COPY deployment/assets ./deployment/assets
RUN cargo build --release -p hana-api

FROM debian:bookworm-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser

WORKDIR /app

COPY --from=builder /build/target/release/hana-api /usr/local/bin/hana-api
# Dashboard reads configs/train.json, data/processed/*, reports/metrics/* and models/registry/* from HANA_ROOT.
COPY configs ./configs
COPY models ./models
COPY reports ./reports
COPY data/processed ./data/processed
RUN mkdir -p /app/models/registry /app/reports/metrics /app/data/processed \
    && chown -R appuser:appuser /app

ENV HANA_ROOT=/app \
    MODEL_PATH=/app/models/checkpoints/best.json \
    HANA_REGISTRY_DIR=/app/models/registry \
    BIND_ADDR=0.0.0.0:8000

USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1
CMD ["hana-api"]
