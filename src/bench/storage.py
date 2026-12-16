"""CSV and SQLite persistence helpers for storing benchmark runs and metrics."""

import csv
from pathlib import Path
import sqlite3
import threading

from src.serve.schemas import MetricRecord


METRIC_FIELDS: tuple[str, ...] = (
    "request_id",
    "prompt",
    "max_tokens",
    "ttft_ms",
    "total_latency_ms",
    "tokens_generated",
    "tokens_per_sec",
    "timestamp",
    "config_name",
)


class MetricsStorage:
    """Thread-safe writer/reader for per-request metrics in SQLite and CSV."""

    def __init__(self, db_path: Path, csv_path: Path) -> None:
        self.db_path = db_path
        self.csv_path = csv_path
        self._lock = threading.Lock()
        self._init_storage()

    def _init_storage(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            with sqlite3.connect(self.db_path, timeout=10.0) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS metrics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        request_id TEXT NOT NULL,
                        prompt TEXT NOT NULL,
                        max_tokens INTEGER NOT NULL,
                        ttft_ms REAL NOT NULL,
                        total_latency_ms REAL NOT NULL,
                        tokens_generated INTEGER NOT NULL,
                        tokens_per_sec REAL NOT NULL,
                        timestamp TEXT NOT NULL,
                        config_name TEXT NOT NULL
                    )
                    """
                )
                conn.commit()

            if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
                with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=METRIC_FIELDS)
                    writer.writeheader()

    def record(self, metric: MetricRecord) -> None:
        """Persist one request metric row to both SQLite and CSV."""
        row = metric.model_dump()
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=10.0) as conn:
                conn.execute(
                    """
                    INSERT INTO metrics (
                        request_id,
                        prompt,
                        max_tokens,
                        ttft_ms,
                        total_latency_ms,
                        tokens_generated,
                        tokens_per_sec,
                        timestamp,
                        config_name
                    ) VALUES (
                        :request_id,
                        :prompt,
                        :max_tokens,
                        :ttft_ms,
                        :total_latency_ms,
                        :tokens_generated,
                        :tokens_per_sec,
                        :timestamp,
                        :config_name
                    )
                    """,
                    row,
                )
                conn.commit()

            write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=METRIC_FIELDS)
                if write_header:
                    writer.writeheader()
                writer.writerow(row)

    def get_recent(self, limit: int = 10) -> list[MetricRecord]:
        """Return the most recent N metric rows ordered newest-first."""
        with self._lock:
            with sqlite3.connect(self.db_path, timeout=10.0) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(
                    """
                    SELECT
                        request_id,
                        prompt,
                        max_tokens,
                        ttft_ms,
                        total_latency_ms,
                        tokens_generated,
                        tokens_per_sec,
                        timestamp,
                        config_name
                    FROM metrics
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                )
                rows = cursor.fetchall()

        return [MetricRecord(**dict(row)) for row in rows]
