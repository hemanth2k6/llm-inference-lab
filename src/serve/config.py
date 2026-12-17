"""Environment-driven configuration for the serving app."""

from dataclasses import dataclass
import os
from pathlib import Path


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Server and model configuration loaded from environment variables."""

    backend: str
    model_name: str
    max_tokens_default: int
    dtype: str
    device: str
    llamacpp_url: str
    vllm_url: str
    allow_concurrency: bool
    config_name: str
    results_db_path: Path
    results_csv_path: Path


def load_settings() -> Settings:
    """Read configuration from environment variables."""
    backend = os.getenv("BACKEND", "hf").strip().lower()
    if backend not in {"hf", "llamacpp", "vllm"}:
        raise ValueError(
            f"Unsupported BACKEND '{backend}'. Expected 'hf', 'llamacpp', or 'vllm'."
        )

    model_name = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
    max_tokens_default = int(os.getenv("MAX_TOKENS_DEFAULT", "128"))
    dtype = os.getenv("DTYPE", "float16").lower()
    device = os.getenv("DEVICE", "auto").lower()
    llamacpp_url = os.getenv("LLAMACPP_URL", "http://127.0.0.1:8081").rstrip("/")
    vllm_url = os.getenv("VLLM_URL", "http://127.0.0.1:8001").rstrip("/")

    # vLLM is inherently concurrent (continuous batching). HF is strictly serialized.
    # llama.cpp defaults to serialized (Phase 3 -np 1) unless ALLOW_CONCURRENCY=true (Phase 4 -np 64).
    default_concurrent = "true" if backend == "vllm" else "false"
    allow_concurrency = _parse_bool(os.getenv("ALLOW_CONCURRENCY", default_concurrent))
    if backend == "hf":
        allow_concurrency = False

    default_config = f"hf-{dtype}" if backend == "hf" else backend
    config_name = os.getenv("CONFIG_NAME", default_config)

    results_db_path = Path(os.getenv("RESULTS_DB_PATH", "results/metrics.db"))
    results_csv_path = Path(os.getenv("RESULTS_CSV_PATH", "results/metrics.csv"))

    return Settings(
        backend=backend,
        model_name=model_name,
        max_tokens_default=max_tokens_default,
        dtype=dtype,
        device=device,
        llamacpp_url=llamacpp_url,
        vllm_url=vllm_url,
        allow_concurrency=allow_concurrency,
        config_name=config_name,
        results_db_path=results_db_path,
        results_csv_path=results_csv_path,
    )
