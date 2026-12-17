"""FastAPI application exposing streaming text generation and health/metrics endpoints."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timezone
import json
import time
from typing import Any
import uuid

from fastapi import FastAPI, Query, Request
from fastapi.responses import StreamingResponse

from src.bench.storage import MetricsStorage
from src.serve.backends import GenerationStats, InferenceBackend, create_backend
from src.serve.config import Settings, load_settings
from src.serve.schemas import (
    GenerateRequest,
    HealthResponse,
    MetricRecord,
    RecentMetricsResponse,
)


def _format_sse(data: dict[str, Any], event: str | None = None) -> str:
    """Format a JSON payload as a Server-Sent Events frame."""
    payload = json.dumps(data, ensure_ascii=False)
    if event:
        return f"event: {event}\ndata: {payload}\n\n"
    return f"data: {payload}\n\n"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load settings, metrics storage, and the configured inference backend once on startup."""
    settings = load_settings()
    storage = MetricsStorage(settings.results_db_path, settings.results_csv_path)
    backend = create_backend(settings)

    app.state.settings = settings
    app.state.storage = storage
    app.state.backend = backend
    app.state.inference_lock = asyncio.Lock()
    try:
        yield
    finally:
        await backend.aclose()


app = FastAPI(
    title="LLM Inference Serving Lab",
    version="0.3.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Return active backend, model, and runtime configuration."""
    settings: Settings = request.app.state.settings
    backend: InferenceBackend = request.app.state.backend
    return HealthResponse(
        status="ok",
        backend=backend.backend_name,
        model_name=settings.model_name,
        dtype=backend.dtype_name,
        device=backend.device,
        max_tokens_default=settings.max_tokens_default,
        config_name=settings.config_name,
    )


@app.post("/generate")
async def generate(payload: GenerateRequest, request: Request) -> StreamingResponse:
    """Stream generated tokens over SSE and log per-request latency metrics."""
    # Capture start time immediately when the request enters the endpoint.
    request_start = time.perf_counter()

    settings: Settings = request.app.state.settings
    storage: MetricsStorage = request.app.state.storage
    backend: InferenceBackend = request.app.state.backend
    inference_lock: asyncio.Lock = request.app.state.inference_lock

    request_id = uuid.uuid4().hex
    max_tokens = (
        payload.max_tokens
        if payload.max_tokens is not None
        else settings.max_tokens_default
    )

    async def event_stream() -> AsyncIterator[str]:
        stats = GenerationStats()
        first_token_time: float | None = None

        # Serialize requests for non-batched baselines; allow full concurrency for vLLM / batched mode.
        lock_ctx = nullcontext() if settings.allow_concurrency else inference_lock
        async with lock_ctx:
            try:
                async for token_text in backend.astream_tokens(
                    prompt=payload.prompt,
                    max_tokens=max_tokens,
                    temperature=payload.temperature,
                    stats=stats,
                ):
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    yield _format_sse({"request_id": request_id, "token": token_text})
            except Exception as exc:  # noqa: BLE001
                yield _format_sse(
                    {"request_id": request_id, "detail": str(exc)},
                    event="error",
                )
                return

            end_time = time.perf_counter()
            total_latency_s = end_time - request_start
            total_latency_ms = total_latency_s * 1000.0
            ttft_ms = (
                (first_token_time - request_start) * 1000.0
                if first_token_time is not None
                else total_latency_ms
            )
            tokens_per_sec = (
                stats.tokens_generated / total_latency_s
                if total_latency_s > 0
                else 0.0
            )

            metric = MetricRecord(
                request_id=request_id,
                prompt=payload.prompt,
                max_tokens=max_tokens,
                ttft_ms=round(ttft_ms, 3),
                total_latency_ms=round(total_latency_ms, 3),
                tokens_generated=stats.tokens_generated,
                tokens_per_sec=round(tokens_per_sec, 3),
                timestamp=datetime.now(timezone.utc).isoformat(),
                config_name=settings.config_name,
            )
            await asyncio.to_thread(storage.record, metric)

            yield _format_sse(
                {
                    "request_id": metric.request_id,
                    "max_tokens": metric.max_tokens,
                    "ttft_ms": metric.ttft_ms,
                    "total_latency_ms": metric.total_latency_ms,
                    "tokens_generated": metric.tokens_generated,
                    "tokens_per_sec": metric.tokens_per_sec,
                    "timestamp": metric.timestamp,
                    "config_name": metric.config_name,
                },
                event="done",
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/metrics/recent", response_model=RecentMetricsResponse)
def get_recent_metrics(
    request: Request,
    limit: int = Query(default=10, ge=1, le=1000),
) -> RecentMetricsResponse:
    """Return the last N logged request metrics from SQLite."""
    storage: MetricsStorage = request.app.state.storage
    rows = storage.get_recent(limit=limit)
    return RecentMetricsResponse(count=len(rows), rows=rows)
