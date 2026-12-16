"""Environment-driven configuration for the serving app."""

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Server and model configuration loaded from environment variables."""

    backend: str
    model_name: str
    max_tokens_default: int
    dtype: str
    device: str
    llamacpp_url: str
    config_name: str
    results_db_path: Path
    results_csv_path: Path


def load_settings() -> Settings:
    """Read configuration from environment variables."""
    backend = os.getenv("BACKEND", "hf").strip().lower()
    if backend not in {"hf", "llamacpp"}:
        raise ValueError(f"Unsupported BACKEND '{backend}'. Expected 'hf' or 'llamacpp'.")

    model_name = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
    max_tokens_default = int(os.getenv("MAX_TOKENS_DEFAULT", "128"))
    dtype = os.getenv("DTYPE", "float16").lower()
    device = os.getenv("DEVICE", "auto").lower()
    llamacpp_url = os.getenv("LLAMACPP_URL", "http://127.0.0.1:8081").rstrip("/")

    default_config = f"hf-{dtype}" if backend == "hf" else "llamacpp"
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
        config_name=config_name,
        results_db_path=results_db_path,
        results_csv_path=results_csv_path,
    )
