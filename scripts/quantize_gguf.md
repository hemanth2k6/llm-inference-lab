# Quantizing `Qwen/Qwen2.5-1.5B-Instruct` to GGUF (`Q8_0` & `Q4_K_M`)

This guide documents how to convert the exact Hugging Face baseline model (`Qwen/Qwen2.5-1.5B-Instruct`) into GGUF `Q8_0` and `Q4_K_M` artifacts for Phase 3 benchmarking using `llama.cpp`.

> **Model consistency rule:** Always convert from the **same** base checkpoint (`Qwen/Qwen2.5-1.5B-Instruct`) used in Phase 1 (`HF FP16`).

---

## 1. Clone and Build `llama.cpp`

### With NVIDIA CUDA (recommended if Phase 1 ran on CUDA)
```bash
git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --config Release -j "$(nproc)"
```

### CPU-only build (if Phase 1 ran on CPU)
```bash
git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --config Release -j "$(nproc)"
```

Install the converter's Python requirements in your virtualenv:
```bash
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
```

---

## 2. Download the Base Hugging Face Snapshot

```bash
mkdir -p models
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
  --local-dir models/Qwen2.5-1.5B-Instruct
```
*(If `huggingface-cli` is renamed in newer `huggingface_hub` versions, use `hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir models/Qwen2.5-1.5B-Instruct`.)*

---

## 3. Convert HF Checkpoint → Intermediate `F16` GGUF

```bash
python3 llama.cpp/convert_hf_to_gguf.py \
  models/Qwen2.5-1.5B-Instruct \
  --outfile models/qwen2.5-1.5b-instruct-f16.gguf \
  --outtype f16
```

---

## 4. Quantize `F16` GGUF → `Q8_0` and `Q4_K_M`

```bash
# 8-bit quantization
./llama.cpp/build/bin/llama-quantize \
  models/qwen2.5-1.5b-instruct-f16.gguf \
  models/qwen2.5-1.5b-instruct-q8_0.gguf \
  Q8_0

# 4-bit K-quant medium
./llama.cpp/build/bin/llama-quantize \
  models/qwen2.5-1.5b-instruct-f16.gguf \
  models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  Q4_K_M
```

---

## 5. Run `llama-server` Fairly for Phase 3

Use `-np 1` (`--parallel 1`) so `llama-server` allocates a **single request slot** (matching Phase 1's single-stream baseline and avoiding multi-slot KV cache pre-allocation that inflates VRAM), and pass `-ngl 99` on GPU (or `-ngl 0` on CPU).

### `Q8_0`
```bash
./llama.cpp/build/bin/llama-server \
  -m models/qwen2.5-1.5b-instruct-q8_0.gguf \
  --host 127.0.0.1 \
  --port 8081 \
  -c 2048 \
  -np 1 \
  -ngl 99
```

### `Q4_K_M`
```bash
./llama.cpp/build/bin/llama-server \
  -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 \
  --port 8081 \
  -c 2048 \
  -np 1 \
  -ngl 99
```

---

## 6. Optional: Measure GGUF Perplexity Directly

Because `src/bench/quality.py`'s built-in `compute_perplexity` uses Hugging Face teacher forcing, you can measure quantized GGUF perplexity on the exact same `ppl.txt` using `llama-perplexity`:

```bash
./llama.cpp/build/bin/llama-perplexity \
  -m models/qwen2.5-1.5b-instruct-q8_0.gguf \
  -f data/ppl.txt \
  -c 512 \
  -ngl 99

./llama.cpp/build/bin/llama-perplexity \
  -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  -f data/ppl.txt \
  -c 512 \
  -ngl 99
```

Then pass the resulting perplexity via `--ppl-value <PPL>` when running `src/bench/run_suite.py` for the `llamacpp` configs.
