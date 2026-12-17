"""Suite orchestrator running load tests across [1, 4, 16, 32], memory sampling, stats, and quality."""

import argparse
import asyncio
import csv
from datetime import datetime, timezone
from pathlib import Path
import platform

import httpx
import torch

from src.bench.load_test import run_load_test
from src.bench.mem import MemorySampler
from src.bench.quality import DEFAULT_SEED, QualityReport, run_quality_eval
from src.bench.stats import RunStats, summarize_raw_csv


CONCURRENCY_LEVELS: tuple[int, ...] = (1, 4, 16, 32, 64)
REPETITIONS: int = 3
FIXED_TEMPERATURE: float = 0.0

SUMMARY_FIELDS: tuple[str, ...] = (
    "config",
    "backend",
    "concurrency",
    "peak_mem_mb",
    "p50_ttft",
    "p95_ttft",
    "p50_latency",
    "p95_latency",
    "p99_latency",
    "throughput_tps",
    "ppl",
    "exact_match",
    "max_tokens",
    "prompt_file",
    "hardware",
    "timestamp",
)


def _detect_hardware() -> str:
    """Capture a short hardware fingerprint to enforce cross-config consistency."""
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.get_device_name(0)}"
    return f"cpu:{platform.machine()}"


def _detect_backend_from_health(generate_url: str) -> str:
    """Query GET /health derived from the /generate URL to identify active backend."""
    health_url = generate_url.rsplit("/", 1)[0] + "/health"
    try:
        resp = httpx.get(health_url, timeout=5.0)
        resp.raise_for_status()
        data = resp.json()
        if "backend" in data:
            return str(data["backend"])
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


def _verify_invariants(
    summary_path: Path,
    max_tokens: int,
    prompt_file: Path,
    hardware: str,
) -> None:
    """Fail if prompts, max_tokens, or hardware differ from existing summary rows."""
    if not summary_path.exists() or summary_path.stat().st_size == 0:
        return

    with summary_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if "max_tokens" not in row or "prompt_file" not in row or "hardware" not in row:
                break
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
    backend_name: str,
    stats_list: list[RunStats],
    peak_mem_by_concurrency: dict[int, float],
    quality: QualityReport,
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
                    "config": run_stats.config_name,
                    "backend": backend_name,
                    "concurrency": run_stats.concurrency,
                    "peak_mem_mb": peak_mem_by_concurrency[run_stats.concurrency],
                    "p50_ttft": run_stats.ttft_p50_ms,
                    "p95_ttft": run_stats.ttft_p95_ms,
                    "p50_latency": run_stats.latency_p50_ms,
                    "p95_latency": run_stats.latency_p95_ms,
                    "p99_latency": run_stats.latency_p99_ms,
                    "throughput_tps": run_stats.throughput_tok_per_s,
                    "ppl": "" if quality.perplexity is None else quality.perplexity,
                    "exact_match": "" if quality.exact_match is None else quality.exact_match,
                    "max_tokens": max_tokens,
                    "prompt_file": str(prompt_file),
                    "hardware": hardware,
                    "timestamp": timestamp,
                }
            )


def run_suite(
    config_name: str,
    backend_name: str | None,
    url: str,
    num_requests: int,
    max_tokens: int,
    prompt_file: Path,
    ppl_file: Path | None,
    ppl_value: float | None,
    qa_file: Path | None,
    qa_max_tokens: int,
    model_name: str,
    dtype_name: str,
    device_name: str,
    mem_mode: str,
    gpu_index: int,
    server_pid: int | None,
    results_dir: Path,
    concurrency_levels: tuple[int, ...] = CONCURRENCY_LEVELS,
) -> Path:
    """Execute load sweeps at [1, 4, 16, 32, 64], sample memory, compute stats & quality."""
    summary_path = results_dir / "summary.csv"
    hardware = _detect_hardware()
    _verify_invariants(summary_path, max_tokens, prompt_file, hardware)

    resolved_backend = backend_name or _detect_backend_from_health(url)

    raw_csv_paths: list[Path] = []
    peak_mem_by_concurrency: dict[int, float] = {}

    for concurrency in concurrency_levels:
        print(
            f"[{config_name} | {resolved_backend}] Running load_test: concurrency={concurrency}, "
            f"requests={num_requests} x {REPETITIONS} reps (with 1 warmup)..."
        )
        with MemorySampler(
            mode=mem_mode,
            gpu_index=gpu_index,
            pid=server_pid,
        ) as mem_sampler:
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
        mem_snap = mem_sampler.snapshot()
        peak_mem_by_concurrency[concurrency] = mem_snap.peak_mb
        print(
            f"[{config_name}] Memory ({mem_snap.source}): "
            f"baseline={mem_snap.baseline_mb} MiB, peak={mem_snap.peak_mb} MiB "
            f"({mem_snap.sample_count} samples)"
        )
        raw_csv_paths.append(raw_path)

    print(f"[{config_name}] Computing median stats from raw CSVs...")
    stats_list = [summarize_raw_csv(path) for path in raw_csv_paths]

    # For HF configs we can run HF teacher-forcing perplexity directly; for external
    # backends (e.g., llamacpp), use --ppl-value measured via llama-perplexity.
    effective_ppl_file = ppl_file if (resolved_backend == "hf" and ppl_value is None) else None
    print(f"[{config_name}] Running quality evaluation (seed={DEFAULT_SEED}, temp=0.0)...")
    quality = run_quality_eval(
        config_name=config_name,
        url=url,
        qa_file=qa_file,
        qa_max_tokens=qa_max_tokens,
        ppl_file=effective_ppl_file,
        model_name=model_name,
        dtype_name=dtype_name,
        device_name=device_name,
        seed=DEFAULT_SEED,
    )
    if ppl_value is not None:
        quality = QualityReport(
            config_name=quality.config_name,
            perplexity=ppl_value,
            exact_match=quality.exact_match,
            exact_match_correct=quality.exact_match_correct,
            exact_match_total=quality.exact_match_total,
            seed=quality.seed,
            temperature=quality.temperature,
        )

    _append_summary_rows(
        summary_path=summary_path,
        backend_name=resolved_backend,
        stats_list=stats_list,
        peak_mem_by_concurrency=peak_mem_by_concurrency,
        quality=quality,
        max_tokens=max_tokens,
        prompt_file=prompt_file,
        hardware=hardware,
    )
    return summary_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for running the full benchmark suite."""
    parser = argparse.ArgumentParser(
        description="Run load tests across concurrency [1, 4, 16, 32], memory, stats, and quality."
    )
    parser.add_argument("--config-name", required=True, help="Config label (e.g., hf-fp16, vllm-fp16).")
    parser.add_argument(
        "--backend",
        default=None,
        choices=["hf", "llamacpp", "vllm"],
        help="Backend name.",
    )
    parser.add_argument(
        "--concurrency-levels",
        default="1,4,16,32,64",
        help="Comma-separated concurrency levels (default: 1,4,16,32,64).",
    )
    parser.add_argument("--url", default="http://localhost:8000/generate", help="Endpoint URL.")
    parser.add_argument("--num-requests", type=int, default=20, help="Requests per repetition.")
    parser.add_argument("--max-tokens", type=int, default=128, help="Fixed max_tokens across configs.")
    parser.add_argument("--prompt-file", type=Path, required=True, help="Fixed prompt file.")
    parser.add_argument("--ppl-file", type=Path, default=None, help="Fixed text file for HF PPL.")
    parser.add_argument(
        "--ppl-value",
        type=float,
        default=None,
        help="Externally measured perplexity (e.g. from llama-perplexity for GGUF configs).",
    )
    parser.add_argument("--qa-file", type=Path, default=None, help="Fixed JSONL file for QA eval.")
    parser.add_argument("--qa-max-tokens", type=int, default=64, help="Max tokens for QA eval.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct", help="HF model for PPL.")
    parser.add_argument("--dtype", default="float16", help="HF dtype for PPL.")
    parser.add_argument("--device", default="auto", help="HF device for PPL.")
    parser.add_argument("--mem-mode", default="auto", choices=["auto", "gpu", "cpu"])
    parser.add_argument("--gpu-index", type=int, default=0, help="GPU index for nvidia-smi sampling.")
    parser.add_argument(
        "--server-pid",
        type=int,
        default=None,
        help="Serving process PID (required when --mem-mode cpu).",
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Output directory.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    concurrency_levels = tuple(
        int(x.strip()) for x in args.concurrency_levels.split(",") if x.strip()
    )
    summary_path = run_suite(
        config_name=args.config_name,
        backend_name=args.backend,
        url=args.url,
        num_requests=args.num_requests,
        max_tokens=args.max_tokens,
        prompt_file=args.prompt_file,
        ppl_file=args.ppl_file,
        ppl_value=args.ppl_value,
        qa_file=args.qa_file,
        qa_max_tokens=args.qa_max_tokens,
        model_name=args.model_name,
        dtype_name=args.dtype,
        device_name=args.device,
        mem_mode=args.mem_mode,
        gpu_index=args.gpu_index,
        server_pid=args.server_pid,
        results_dir=args.results_dir,
        concurrency_levels=concurrency_levels,
    )
    print(f"Updated summary metrics at {summary_path}")


if __name__ == "__main__":
    main()
