"""Environment-driven configuration for the Phase 1 baseline serving app."""

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Server and model configuration loaded from environment variables."""

    model_name: str
    max_tokens_default: int
    dtype: str
    device: str
    config_name: str
    results_db_path: Path
    results_csv_path: Path


def load_settings() -> Settings:
    """Read configuration from environment variables with Phase 1 defaults."""
    model_name = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
    max_tokens_default = int(os.getenv("MAX_TOKENS_DEFAULT", "128"))
    dtype = os.getenv("DTYPE", "float16").lower()
    device = os.getenv("DEVICE", "auto").lower()
    config_name = os.getenv("CONFIG_NAME", f"hf-{dtype}")
    results_db_path = Path(os.getenv("RESULTS_DB_PATH", "results/metrics.db"))
    results_csv_path = Path(os.getenv("RESULTS_CSV_PATH", "results/metrics.csv"))

    return Settings(
        model_name=model_name,
        max_tokens_default=max_tokens_default,
        dtype=dtype,
        device=device,
        config_name=config_name,
        results_db_path=results_db_path,
        results_csv_path=results_csv_path,
    )
