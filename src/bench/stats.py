"""Latency percentile and throughput aggregation functions (to be implemented)."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunStats:
    """Aggregated benchmark summary across repetitions for one (config, concurrency)."""

    config_name: str
    concurrency: int
    num_requests: int
    success_count: int
    error_count: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    throughput_tok_per_s: float
    req_per_s: float


def percentile(values: Sequence[float], q: float) -> float:
    """Compute the q-th percentile (0 <= q <= 100) of a non-empty sequence of numbers.

    Args:
        values: Numeric observations (e.g., per-request TTFT or total latency in ms).
        q: Percentile rank in [0, 100], such as 50, 95, or 99.

    Returns:
        The q-th percentile value.
    """
    raise NotImplementedError


def compute_throughput(
    tokens_generated: Sequence[int],
    start_times_s: Sequence[float],
    end_times_s: Sequence[float],
) -> tuple[float, float]:
    """Compute aggregate system throughput (tokens/s and requests/s) over wall-clock time.

    Uses the full active window from the earliest request start to the latest request end
    across all concurrent requests in a repetition:
        wall_time_s = max(end_times_s) - min(start_times_s)

    Args:
        tokens_generated: Output token counts for completed requests in one repetition.
        start_times_s: Monotonic start timestamps (seconds) for those requests.
        end_times_s: Monotonic finish timestamps (seconds) for those requests.

    Returns:
        Tuple of (tokens_per_sec, requests_per_sec).
    """
    raise NotImplementedError


def summarize_repetition(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Compute p50/p95/p99 TTFT, p50/p95/p99 latency, and throughput for one repetition.

    Filter to successful rows (e.g., status == "ok") when computing latency percentiles
    and token throughput, while also tracking success_count and error_count.

    Args:
        rows: Parsed CSV row dictionaries belonging to a single repetition.

    Returns:
        Dictionary of summary metrics for that single repetition.
    """
    raise NotImplementedError


def summarize_raw_csv(csv_path: Path) -> RunStats:
    """Load raw_{config}_{concurrency}.csv, summarize each repetition, and take medians.

    Each config/concurrency run records 3 repetitions (repetition=1, 2, 3). Compute
    per-repetition metrics via summarize_repetition(), then take the median across
    repetitions for each reported metric.

    Args:
        csv_path: Path to results/raw_{config}_{concurrency}.csv.

    Returns:
        RunStats containing the median metrics across repetitions.
    """
    raise NotImplementedError
