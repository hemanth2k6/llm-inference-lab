"""Request, response, and streaming chunk schemas for the serving API."""

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    """Input payload for POST /generate."""

    prompt: str = Field(..., min_length=1, description="Input prompt text.")
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        le=4096,
        description="Maximum number of tokens to generate; defaults to MAX_TOKENS_DEFAULT.",
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature. Use 0 for greedy decoding.",
    )


class MetricRecord(BaseModel):
    """Per-request latency and throughput record persisted to SQLite and CSV."""

    request_id: str
    prompt: str
    max_tokens: int
    ttft_ms: float
    total_latency_ms: float
    tokens_generated: int
    tokens_per_sec: float
    timestamp: str
    config_name: str


class RecentMetricsResponse(BaseModel):
    """Response payload for GET /metrics/recent."""

    count: int
    rows: list[MetricRecord]


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    backend: str
    model_name: str
    dtype: str
    device: str
    max_tokens_default: int
    config_name: str
