"""Async httpx load tester that streams SSE responses and writes raw per-request metrics."""

import argparse
import asyncio
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
import uuid

import httpx


RAW_FIELDS: tuple[str, ...] = (
    "request_id",
    "config_name",
    "concurrency",
    "repetition",
    "prompt_index",
    "max_tokens",
    "ttft_ms",
    "total_latency_ms",
    "tokens_generated",
    "start_time_s",
    "end_time_s",
    "status",
    "error",
)


@dataclass(frozen=True)
class RawRequestRow:
    """Single measured request written to results/raw_{config}_{concurrency}.csv."""

    request_id: str
    config_name: str
    concurrency: int
    repetition: int
    prompt_index: int
    max_tokens: int
    ttft_ms: float
    total_latency_ms: float
    tokens_generated: int
    start_time_s: float
    end_time_s: float
    status: str
    error: str


def load_prompts(prompt_file: Path) -> list[str]:
    """Load prompts from a .jsonl file ({"prompt": ...}) or plain text (1 prompt/line)."""
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")

    prompts: list[str] = []
    with prompt_file.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if prompt_file.suffix.lower() == ".jsonl":
                obj = json.loads(line)
                prompt = str(obj["prompt"]).strip()
            else:
                prompt = line
            if prompt:
                prompts.append(prompt)

    if not prompts:
        raise ValueError(f"No non-empty prompts found in {prompt_file}")
    return prompts


def _extract_token_text(payload: dict) -> str:
    """Extract token text from Phase 1 SSE payload or OpenAI-compatible chunk."""
    if "token" in payload:
        return str(payload["token"])
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        delta = choices[0].get("delta") or {}
        if "content" in delta and delta["content"] is not None:
            return str(delta["content"])
        if "text" in choices[0] and choices[0]["text"] is not None:
            return str(choices[0]["text"])
    return ""


async def send_streaming_request(
    client: httpx.AsyncClient,
    url: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    run_origin_s: float,
    config_name: str,
    concurrency: int,
    repetition: int,
    prompt_index: int,
) -> RawRequestRow:
    """Send one POST streaming request and measure TTFT, total latency, and tokens."""
    request_id = uuid.uuid4().hex
    payload = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    req_start = time.perf_counter()
    first_token_time: float | None = None
    streamed_chunks = 0
    server_tokens_generated: int | None = None
    current_event: str | None = None

    try:
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            async for raw_line in response.aiter_lines():
                line = raw_line.strip()
                if not line:
                    current_event = None
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    current_event = line.removeprefix("event:").strip()
                    continue
                if not line.startswith("data:"):
                    continue

                data_str = line.removeprefix("data:").strip()
                if data_str == "[DONE]":
                    break

                data = json.loads(data_str)

                if current_event == "error":
                    detail = data.get("detail", "Server returned SSE error event")
                    raise RuntimeError(str(detail))

                if current_event == "done":
                    if "tokens_generated" in data:
                        server_tokens_generated = int(data["tokens_generated"])
                    continue

                token_text = _extract_token_text(data)
                if token_text:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    streamed_chunks += 1

        req_end = time.perf_counter()
        total_latency_ms = (req_end - req_start) * 1000.0
        ttft_ms = (
            (first_token_time - req_start) * 1000.0
            if first_token_time is not None
            else total_latency_ms
        )
        tokens_generated = (
            server_tokens_generated
            if server_tokens_generated is not None
            else streamed_chunks
        )

        return RawRequestRow(
            request_id=request_id,
            config_name=config_name,
            concurrency=concurrency,
            repetition=repetition,
            prompt_index=prompt_index,
            max_tokens=max_tokens,
            ttft_ms=round(ttft_ms, 3),
            total_latency_ms=round(total_latency_ms, 3),
            tokens_generated=tokens_generated,
            start_time_s=round(req_start - run_origin_s, 6),
            end_time_s=round(req_end - run_origin_s, 6),
            status="ok",
            error="",
        )
    except Exception as exc:  # noqa: BLE001
        req_end = time.perf_counter()
        return RawRequestRow(
            request_id=request_id,
            config_name=config_name,
            concurrency=concurrency,
            repetition=repetition,
            prompt_index=prompt_index,
            max_tokens=max_tokens,
            ttft_ms=0.0,
            total_latency_ms=round((req_end - req_start) * 1000.0, 3),
            tokens_generated=0,
            start_time_s=round(req_start - run_origin_s, 6),
            end_time_s=round(req_end - run_origin_s, 6),
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )


async def _run_warmup(
    client: httpx.AsyncClient,
    url: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> None:
    """Execute 1 warmup request before measurement (result is discarded)."""
    row = await send_streaming_request(
        client=client,
        url=url,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        run_origin_s=time.perf_counter(),
        config_name="warmup",
        concurrency=1,
        repetition=0,
        prompt_index=0,
    )
    if row.status != "ok":
        raise RuntimeError(f"Warmup request failed: {row.error}")


async def _run_repetition(
    client: httpx.AsyncClient,
    url: str,
    prompts: list[str],
    concurrency: int,
    num_requests: int,
    max_tokens: int,
    temperature: float,
    config_name: str,
    repetition: int,
) -> list[RawRequestRow]:
    """Fire num_requests bounded by an asyncio.Semaphore(concurrency)."""
    semaphore = asyncio.Semaphore(concurrency)
    run_origin_s = time.perf_counter()

    async def _bounded_call(req_idx: int) -> RawRequestRow:
        prompt_index = req_idx % len(prompts)
        async with semaphore:
            return await send_streaming_request(
                client=client,
                url=url,
                prompt=prompts[prompt_index],
                max_tokens=max_tokens,
                temperature=temperature,
                run_origin_s=run_origin_s,
                config_name=config_name,
                concurrency=concurrency,
                repetition=repetition,
                prompt_index=prompt_index,
            )

    tasks = [asyncio.create_task(_bounded_call(i)) for i in range(num_requests)]
    return await asyncio.gather(*tasks)


def write_raw_csv(output_path: Path, rows: list[RawRequestRow]) -> None:
    """Write all measured request rows across repetitions to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


async def run_load_test(
    url: str,
    concurrency: int,
    num_requests: int,
    max_tokens: int,
    prompt_file: Path,
    config_name: str,
    repetitions: int = 3,
    temperature: float = 0.0,
    results_dir: Path = Path("results"),
) -> Path:
    """Warm up once, run all repetitions at the target concurrency, and save raw CSV."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if num_requests < 1:
        raise ValueError("num_requests must be >= 1")
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")

    prompts = load_prompts(prompt_file)
    output_path = results_dir / f"raw_{config_name}_{concurrency}.csv"

    timeout = httpx.Timeout(connect=10.0, read=600.0, write=10.0, pool=600.0)
    limits = httpx.Limits(
        max_connections=max(concurrency * 2, 128),
        max_keepalive_connections=max(concurrency, 64),
    )

    all_rows: list[RawRequestRow] = []
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        # Rule: always warm up (1 request) before measuring.
        await _run_warmup(
            client=client,
            url=url,
            prompt=prompts[0],
            max_tokens=max_tokens,
            temperature=temperature,
        )

        for rep in range(1, repetitions + 1):
            rep_rows = await _run_repetition(
                client=client,
                url=url,
                prompts=prompts,
                concurrency=concurrency,
                num_requests=num_requests,
                max_tokens=max_tokens,
                temperature=temperature,
                config_name=config_name,
                repetition=rep,
            )
            all_rows.extend(rep_rows)

    write_raw_csv(output_path, all_rows)
    return output_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for standalone load test runs."""
    parser = argparse.ArgumentParser(
        description="Async SSE load tester for LLM inference endpoints."
    )
    parser.add_argument("--url", required=True, help="Target POST /generate URL.")
    parser.add_argument("--concurrency", type=int, required=True, help="Max in-flight requests.")
    parser.add_argument("--num-requests", type=int, required=True, help="Requests per repetition.")
    parser.add_argument("--max-tokens", type=int, required=True, help="max_tokens sent per request.")
    parser.add_argument("--prompt-file", type=Path, required=True, help="Path to prompts (.txt or .jsonl).")
    parser.add_argument("--config-name", required=True, help="Config identifier for output naming.")
    parser.add_argument("--repetitions", type=int, default=3, help="Number of repetitions (default: 3).")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Output directory.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    output_path = asyncio.run(
        run_load_test(
            url=args.url,
            concurrency=args.concurrency,
            num_requests=args.num_requests,
            max_tokens=args.max_tokens,
            prompt_file=args.prompt_file,
            config_name=args.config_name,
            repetitions=args.repetitions,
            results_dir=args.results_dir,
        )
    )
    print(f"Wrote raw load test results to {output_path}")


if __name__ == "__main__":
    main()
