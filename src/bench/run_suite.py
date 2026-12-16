"""Suite orchestrator running load tests across [1, 4, 16, 32], stats, and quality eval."""

import argparse
import asyncio
import csv
from datetime import datetime, timezone
from pathlib import Path
import platform

import torch

from src.bench.load_test import run_load_test
from src.bench.quality import DEFAULT_SEED, QualityReport, run_quality_eval
from src.bench.stats import RunStats, summarize_raw_csv


CONCURRENCY_LEVELS: tuple[int, ...] = (1, 4, 16, 32)
REPETITIONS: int = 3
FIXED_TEMPERATURE: float = 0.0

SUMMARY_FIELDS: tuple[str, ...] = (
    "config_name",
    "concurrency",
    "num_requests",
    "repetitions",
    "max_tokens",
    "prompt_file",
    "success_count",
    "error_count",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "throughput_tok_per_s",
    "req_per_s",
    "perplexity",
    "exact_match",
    "exact_match_correct",
    "exact_match_total",
    "hardware",
    "timestamp",
)


def _detect_hardware() -> str:
    """Capture a short hardware fingerprint to enforce cross-config consistency."""
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.get_device_name(0)}"
    return f"cpu:{platform.machine()}"


def _verify_invariants(
    summary_path: Path,
    max_tokens: int,
    prompt_file: Path,
    hardware: str,
) -> None:
    """Warn or fail if prompts, max_tokens, or hardware differ from existing summary rows."""
    if not summary_path.exists() or summary_path.stat().st_size == 0:
        return

    with summary_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            prev_max_tokens = int(row["max_tokens"])
            prev_prompt_file = row["prompt_file"]
            prev_hardware = row["hardware"]
            if prev_max_tokens != max_tokens:
                raise ValueError(
                    f"Config drift detected: existing summary uses max_tokens={prev_max_tokens}, "
                    f"got {max_tokens}."
                )
            if prev_prompt_file != str(prompt_file):
                raise ValueError(
                    f"Config drift detected: existing summary uses prompt_file={prev_prompt_file}, "
                    f"got {prompt_file}."
                )
            if prev_hardware != hardware:
                raise ValueError(
                    f"Hardware drift detected: existing summary ran on {prev_hardware}, "
                    f"current is {hardware}."
                )
            break


def _append_summary_rows(
    summary_path: Path,
    stats_list: list[RunStats],
    quality: QualityReport,
    num_requests: int,
    max_tokens: int,
    prompt_file: Path,
    hardware: str,
) -> None:
    """Append one summary row per concurrency level to results/summary.csv."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not summary_path.exists() or summary_path.stat().st_size == 0
    timestamp = datetime.now(timezone.utc).isoformat()

    with summary_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        if write_header:
            writer.writeheader()

        for run_stats in stats_list:
            writer.writerow(
                {
                    "config_name": run_stats.config_name,
                    "concurrency": run_stats.concurrency,
                    "num_requests": num_requests,
                    "repetitions": REPETITIONS,
                    "max_tokens": max_tokens,
                    "prompt_file": str(prompt_file),
                    "success_count": run_stats.success_count,
                    "error_count": run_stats.error_count,
                    "ttft_p50_ms": run_stats.ttft_p50_ms,
                    "ttft_p95_ms": run_stats.ttft_p95_ms,
                    "ttft_p99_ms": run_stats.ttft_p99_ms,
                    "latency_p50_ms": run_stats.latency_p50_ms,
                    "latency_p95_ms": run_stats.latency_p95_ms,
                    "latency_p99_ms": run_stats.latency_p99_ms,
                    "throughput_tok_per_s": run_stats.throughput_tok_per_s,
                    "req_per_s": run_stats.req_per_s,
                    "perplexity": "" if quality.perplexity is None else quality.perplexity,
                    "exact_match": "" if quality.exact_match is None else quality.exact_match,
                    "exact_match_correct": quality.exact_match_correct,
                    "exact_match_total": quality.exact_match_total,
                    "hardware": hardware,
                    "timestamp": timestamp,
                }
            )


def run_suite(
    config_name: str,
    url: str,
    num_requests: int,
    max_tokens: int,
    prompt_file: Path,
    ppl_file: Path | None,
    qa_file: Path | None,
    qa_max_tokens: int,
    model_name: str,
    dtype_name: str,
    device_name: str,
    results_dir: Path,
) -> Path:
    """Execute load sweeps at [1, 4, 16, 32], compute stats & quality, and save summary.csv."""
    summary_path = results_dir / "summary.csv"
    hardware = _detect_hardware()
    _verify_invariants(summary_path, max_tokens, prompt_file, hardware)

    raw_csv_paths: list[Path] = []
    for concurrency in CONCURRENCY_LEVELS:
        print(
            f"[{config_name}] Running load_test: concurrency={concurrency}, "
            f"requests={num_requests} x {REPETITIONS} reps (with 1 warmup)..."
        )
        raw_path = asyncio.run(
            run_load_test(
                url=url,
                concurrency=concurrency,
                num_requests=num_requests,
                max_tokens=max_tokens,
                prompt_file=prompt_file,
                config_name=config_name,
                repetitions=REPETITIONS,
                temperature=FIXED_TEMPERATURE,
                results_dir=results_dir,
            )
        )
        raw_csv_paths.append(raw_path)

    print(f"[{config_name}] Computing median stats from raw CSVs...")
    stats_list = [summarize_raw_csv(path) for path in raw_csv_paths]

    print(f"[{config_name}] Running quality evaluation (seed={DEFAULT_SEED}, temp=0.0)...")
    quality = run_quality_eval(
        config_name=config_name,
        url=url,
        qa_file=qa_file,
        qa_max_tokens=qa_max_tokens,
        ppl_file=ppl_file,
        model_name=model_name,
        dtype_name=dtype_name,
        device_name=device_name,
        seed=DEFAULT_SEED,
    )

    _append_summary_rows(
        summary_path=summary_path,
        stats_list=stats_list,
        quality=quality,
        num_requests=num_requests,
        max_tokens=max_tokens,
        prompt_file=prompt_file,
        hardware=hardware,
    )
    return summary_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for running the full benchmark suite."""
    parser = argparse.ArgumentParser(
        description="Run load tests across concurrency [1, 4, 16, 32], stats, and quality eval."
    )
    parser.add_argument("--config-name", required=True, help="Config identifier (e.g., hf-fp16).")
    parser.add_argument("--url", default="http://localhost:8000/generate", help="Endpoint URL.")
    parser.add_argument("--num-requests", type=int, default=20, help="Requests per repetition.")
    parser.add_argument("--max-tokens", type=int, default=128, help="Fixed max_tokens across configs.")
    parser.add_argument("--prompt-file", type=Path, required=True, help="Fixed prompt file.")
    parser.add_argument("--ppl-file", type=Path, default=None, help="Fixed text file for HF PPL.")
    parser.add_argument("--qa-file", type=Path, default=None, help="Fixed JSONL file for QA eval.")
    parser.add_argument("--qa-max-tokens", type=int, default=64, help="Max tokens for QA eval.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct", help="HF model for PPL.")
    parser.add_argument("--dtype", default="float16", help="HF dtype for PPL.")
    parser.add_argument("--device", default="auto", help="HF device for PPL.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Output directory.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    summary_path = run_suite(
        config_name=args.config_name,
        url=args.url,
        num_requests=args.num_requests,
        max_tokens=args.max_tokens,
        prompt_file=args.prompt_file,
        ppl_file=args.ppl_file,
        qa_file=args.qa_file,
        qa_max_tokens=args.qa_max_tokens,
        model_name=args.model_name,
        dtype_name=args.dtype,
        device_name=args.device,
        results_dir=args.results_dir,
    )
    print(f"Updated summary metrics at {summary_path}")


if __name__ == "__main__":
    main()
