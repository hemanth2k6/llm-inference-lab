# LLM Inference Serving Lab

A controlled benchmarking lab for serving a single small open-source LLM behind a streaming API, applying quantization and batching optimizations, and measuring **latency**, **throughput**, **memory**, and **quality** honestly.

## Experiment Constraint

Every experiment uses **one model only** (e.g., `Qwen/Qwen2.5-1.5B-Instruct` or `meta-llama/Llama-3.2-1B-Instruct`) so hardware, prompt sets, and metrics remain directly comparable across backends.

## Stack

- **API:** Python + FastAPI (SSE streaming)
- **Backends:** Hugging Face (`FP16` baseline), `llama.cpp` server (`GGUF` quantizations), `vLLM` (continuous batching)
- **Load Testing:** `async httpx` / `Locust`
- **Storage:** SQLite or CSV (`results/`)
- **Visualization:** `matplotlib`

## Architecture

> **Placeholder:** Architecture diagram and component flow to be added once the serving API and backend adapters are wired up.

```text
[Load Tester (httpx / Locust)]
        │  SSE / HTTP
        ▼
[FastAPI Serving Layer (src/serve/)]
        │
        ├──► Hugging Face (FP16 Baseline)
        ├──► llama.cpp server (GGUF Q4 / Q5 / Q8)
        └──► vLLM (Continuous Batching)
        │
        ▼
[Results Store (SQLite / CSV)] ──► [Charts (matplotlib)]
```

## Project Structure

- `src/serve/` — FastAPI streaming API, schemas, and inference backend adapters.
- `src/bench/` — Load testing, quality evaluation, and CSV/SQLite persistence.
- `src/plot/` — Matplotlib chart generation for latency, throughput, memory, and quality.
- `results/` — Raw CSV/SQLite benchmark outputs and generated plots.
- `notebooks/` — Optional exploratory analysis notebooks.

## Phases

### 1. Baseline
- Select and lock a single small open-source model (`Qwen2.5 1.5B` or `Llama 3.2 1B`).
- Stand up the Hugging Face `FP16` reference path behind the FastAPI streaming API.
- Record single-stream sanity checks (TTFT, ITL/TPOT, tokens/sec, peak VRAM/RAM).

### 2. Harness
- Build the reproducible load-testing harness (`async httpx` / `Locust`) for concurrency sweeps.
- Build the quality evaluation harness (perplexity / deterministic prompt checks) against the `FP16` baseline.
- Persist every run's configuration and metrics cleanly to CSV/SQLite in `results/`.

### 3. Quantization
- Convert/run the same model in `llama.cpp` server across `GGUF` quantization levels (e.g., `Q8_0`, `Q5_K_M`, `Q4_K_M`).
- Benchmark latency, throughput, memory footprint, and quality degradation vs. `FP16`.

### 4. Batching
- Serve the same model with `vLLM` to enable continuous batching and PagedAttention.
- Sweep concurrency levels to compare `TTFT`, tail latency (`p95`/`p99`), and aggregate token throughput against static/unbatched serving.

### 5. Prove & Ship
- Generate comparison charts (`matplotlib`) showing the honest latency–throughput–memory–quality tradeoffs.
- Document reproducible setup, hardware specs, methodology caveats, and final findings in this README.
