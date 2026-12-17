"""Latency percentile and throughput aggregation functions."""

from collections import defaultdict
from collections.abc import Sequence
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import statistics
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
    if not values:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    if not (0.0 <= q <= 100.0):
        raise ValueError(f"Percentile q must be in [0, 100], got {q}.")

    sorted_vals = sorted(float(v) for v in values)
    if len(sorted_vals) == 1:
        return sorted_vals[0]

    pos = (q / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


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
    if not (len(tokens_generated) == len(start_times_s) == len(end_times_s)):
        raise ValueError("tokens_generated, start_times_s, and end_times_s must have equal length.")
    if not tokens_generated:
        return (0.0, 0.0)

    wall_time_s = max(end_times_s) - min(start_times_s)
    if wall_time_s <= 0.0:
        return (0.0, 0.0)

    total_tokens = sum(tokens_generated)
    return (total_tokens / wall_time_s, len(tokens_generated) / wall_time_s)


def summarize_repetition(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Compute p50/p95/p99 TTFT, p50/p95/p99 latency, and throughput for one repetition.

    Filter to successful rows (e.g., status == "ok") when computing latency percentiles
    and token throughput, while also tracking success_count and error_count.

    Args:
        rows: Parsed CSV row dictionaries belonging to a single repetition.

    Returns:
        Dictionary of summary metrics for that single repetition.
    """
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    success_count = len(ok_rows)
    error_count = len(rows) - success_count

    if not ok_rows:
        return {
            "success_count": 0.0,
            "error_count": float(error_count),
            "ttft_p50_ms": 0.0,
            "ttft_p95_ms": 0.0,
            "ttft_p99_ms": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "latency_p99_ms": 0.0,
            "throughput_tok_per_s": 0.0,
            "req_per_s": 0.0,
        }

    ttfts = [float(r["ttft_ms"]) for r in ok_rows]
    latencies = [float(r["total_latency_ms"]) for r in ok_rows]
    tokens = [int(r["tokens_generated"]) for r in ok_rows]
    starts = [float(r["start_time_s"]) for r in ok_rows]
    ends = [float(r["end_time_s"]) for r in ok_rows]

    tok_per_s, req_per_s = compute_throughput(tokens, starts, ends)

    return {
        "success_count": float(success_count),
        "error_count": float(error_count),
        "ttft_p50_ms": percentile(ttfts, 50.0),
        "ttft_p95_ms": percentile(ttfts, 95.0),
        "ttft_p99_ms": percentile(ttfts, 99.0),
        "latency_p50_ms": percentile(latencies, 50.0),
        "latency_p95_ms": percentile(latencies, 95.0),
        "latency_p99_ms": percentile(latencies, 99.0),
        "throughput_tok_per_s": tok_per_s,
        "req_per_s": req_per_s,
    }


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
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw CSV file not found: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    if not rows:
        raise ValueError(f"Raw CSV file is empty: {csv_path}")

    config_name = rows[0]["config_name"]
    concurrency = int(rows[0]["concurrency"])

    by_rep: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_rep[int(row["repetition"])].append(row)

    rep_summaries = [summarize_repetition(by_rep[rep]) for rep in sorted(by_rep)]
    num_requests = int(statistics.median(len(by_rep[rep]) for rep in sorted(by_rep)))

    def _med(key: str) -> float:
        return round(float(statistics.median(s[key] for s in rep_summaries)), 3)

    return RunStats(
        config_name=config_name,
        concurrency=concurrency,
        num_requests=num_requests,
        success_count=int(round(statistics.median(s["success_count"] for s in rep_summaries))),
        error_count=int(round(statistics.median(s["error_count"] for s in rep_summaries))),
        ttft_p50_ms=_med("ttft_p50_ms"),
        ttft_p95_ms=_med("ttft_p95_ms"),
        ttft_p99_ms=_med("ttft_p99_ms"),
        latency_p50_ms=_med("latency_p50_ms"),
        latency_p95_ms=_med("latency_p95_ms"),
        latency_p99_ms=_med("latency_p99_ms"),
        throughput_tok_per_s=_med("throughput_tok_per_s"),
        req_per_s=_med("req_per_s"),
    )
