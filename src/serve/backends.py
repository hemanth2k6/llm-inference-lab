"""Inference backend adapters for Hugging Face FP16, llama.cpp GGUF, and vLLM."""

import asyncio
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
import json
import queue
import threading
from typing import Any, Protocol

import httpx
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)
from transformers.generation.streamers import BaseStreamer

from src.serve.config import Settings


_DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_dtype(dtype_name: str) -> torch.dtype:
    """Map a DTYPE env string to a PyTorch dtype."""
    key = dtype_name.strip().lower()
    if key not in _DTYPE_MAP:
        supported = ", ".join(sorted(_DTYPE_MAP))
        raise ValueError(f"Unsupported DTYPE '{dtype_name}'. Expected one of: {supported}")
    return _DTYPE_MAP[key]


def resolve_device(device_name: str) -> str:
    """Resolve DEVICE='auto' to cuda if available, otherwise cpu."""
    cleaned = device_name.strip().lower()
    if cleaned == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_name.strip()


@dataclass
class GenerationStats:
    """Mutable stats populated during a streaming generation call."""

    tokens_generated: int = 0
    error: BaseException | None = None


class InferenceBackend(Protocol):
    """Common async interface implemented by all serving backends."""

    backend_name: str
    dtype_name: str
    device: str

    async def astream_tokens(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        stats: GenerationStats,
    ) -> AsyncIterator[str]:
        """Yield text chunks token-by-token and populate stats."""
        ...

    async def aclose(self) -> None:
        """Release backend resources on server shutdown."""
        ...


class _TokenIdStreamer(BaseStreamer):
    """Push each generated token ID onto a queue immediately without word buffering."""

    def __init__(self) -> None:
        self.queue: queue.Queue[int | None] = queue.Queue()
        self._prompt_seen = False

    def put(self, value: torch.Tensor) -> None:
        if not self._prompt_seen:
            self._prompt_seen = True
            return

        for token_id in value.reshape(-1).tolist():
            self.queue.put(int(token_id))

    def end(self) -> None:
        self.queue.put(None)


class _StopOnEvent(StoppingCriteria):
    """Stop HF generation cleanly if the HTTP client disconnects."""

    def __init__(self, stop_event: threading.Event) -> None:
        self._stop_event = stop_event

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
        **kwargs: Any,
    ) -> bool:
        return self._stop_event.is_set()


class HFBaselineBackend:
    """Single-request Hugging Face causal LM backend (Phase 1 naive baseline)."""

    backend_name = "hf"

    def __init__(self, model_name: str, dtype_name: str, device_name: str) -> None:
        self.model_name = model_name
        self.dtype_name = dtype_name
        self.torch_dtype = resolve_dtype(dtype_name)
        self.device = resolve_device(device_name)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=self.torch_dtype,
        ).to(self.device)
        self.model.eval()

    def _sync_stream_tokens(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        stats: GenerationStats,
        stop_event: threading.Event,
    ) -> Iterator[str]:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        streamer = _TokenIdStreamer()

        generate_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": max_tokens,
            "streamer": streamer,
            "pad_token_id": self.tokenizer.pad_token_id,
            "stopping_criteria": StoppingCriteriaList([_StopOnEvent(stop_event)]),
        }
        if temperature <= 0.0:
            generate_kwargs["do_sample"] = False
        else:
            generate_kwargs["do_sample"] = True
            generate_kwargs["temperature"] = temperature

        def _run_generate() -> None:
            try:
                with torch.inference_mode():
                    self.model.generate(**generate_kwargs)
            except BaseException as exc:  # noqa: BLE001
                stats.error = exc
            finally:
                streamer.end()

        thread = threading.Thread(target=_run_generate, daemon=True)
        thread.start()

        generated_ids: list[int] = []
        emitted_len = 0

        try:
            while True:
                token_id = streamer.queue.get()
                if token_id is None:
                    break

                generated_ids.append(token_id)
                stats.tokens_generated = len(generated_ids)

                decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                if decoded.endswith("\ufffd"):
                    continue

                delta = decoded[emitted_len:]
                if delta:
                    emitted_len = len(decoded)
                    yield delta

            if generated_ids:
                final_decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                tail = final_decoded[emitted_len:]
                if tail:
                    yield tail
        finally:
            stop_event.set()
            thread.join()

        if stats.error is not None:
            raise stats.error

    async def astream_tokens(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        stats: GenerationStats,
    ) -> AsyncIterator[str]:
        """Bridge sync HF token queue cleanly onto asyncio without blocking the event loop."""
        stop_event = threading.Event()
        gen = self._sync_stream_tokens(prompt, max_tokens, temperature, stats, stop_event)
        sentinel = object()

        def _next_or_sentinel() -> str | object:
            try:
                return next(gen)
            except StopIteration:
                return sentinel

        try:
            while True:
                chunk = await asyncio.to_thread(_next_or_sentinel)
                if chunk is sentinel:
                    break
                yield str(chunk)
        finally:
            stop_event.set()
            gen.close()

    async def aclose(self) -> None:
        """No persistent network handles to close for in-process HF backend."""


class LlamaCppBackend:
    """Async SSE proxy backend forwarding requests to llama.cpp llama-server /completion."""

    backend_name = "llamacpp"

    def __init__(self, base_url: str, model_name: str, timeout_s: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.dtype_name = "gguf"
        self.device = f"llamacpp@{self.base_url}"
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=timeout_s, write=10.0, pool=timeout_s),
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
        )

    async def astream_tokens(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        stats: GenerationStats,
    ) -> AsyncIterator[str]:
        """Forward prompt to llama-server /completion and re-yield SSE content chunks."""
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "stream": True,
            "cache_prompt": False,
            "repeat_penalty": 1.0,
        }

        chunk_count = 0
        predicted_tokens: int | None = None

        async with self.client.stream(
            "POST",
            f"{self.base_url}/completion",
            json=payload,
        ) as response:
            response.raise_for_status()
            async for raw_line in response.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue

                data_str = line.removeprefix("data:").strip()
                if data_str == "[DONE]":
                    break

                data = json.loads(data_str)

                if "tokens_predicted" in data and data["tokens_predicted"] is not None:
                    predicted_tokens = int(data["tokens_predicted"])
                elif isinstance(data.get("timings"), dict) and "predicted_n" in data["timings"]:
                    predicted_tokens = int(data["timings"]["predicted_n"])

                content = data.get("content")
                if content:
                    chunk_count += 1
                    stats.tokens_generated = (
                        predicted_tokens if predicted_tokens is not None else chunk_count
                    )
                    yield str(content)

                if data.get("stop") is True:
                    break

        stats.tokens_generated = (
            predicted_tokens if predicted_tokens is not None else chunk_count
        )

    async def aclose(self) -> None:
        """Close the underlying async HTTP client."""
        await self.client.aclose()


class VLLMBackend:
    """Async SSE proxy backend forwarding requests to vLLM's OpenAI /v1/completions API."""

    backend_name = "vllm"

    def __init__(
        self,
        base_url: str,
        model_name: str,
        dtype_name: str,
        timeout_s: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.dtype_name = dtype_name
        self.device = f"vllm@{self.base_url}"
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=timeout_s, write=10.0, pool=timeout_s),
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
        )

    async def astream_tokens(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        stats: GenerationStats,
    ) -> AsyncIterator[str]:
        """Forward prompt to vLLM /v1/completions and re-yield streamed text chunks."""
        payload: dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        chunk_count = 0
        usage_tokens: int | None = None

        async with self.client.stream(
            "POST",
            f"{self.base_url}/v1/completions",
            json=payload,
        ) as response:
            response.raise_for_status()
            async for raw_line in response.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue

                data_str = line.removeprefix("data:").strip()
                if data_str == "[DONE]":
                    break

                data = json.loads(data_str)

                usage = data.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                    usage_tokens = int(usage["completion_tokens"])

                choices = data.get("choices") or []
                if choices:
                    text = choices[0].get("text")
                    if text:
                        chunk_count += 1
                        stats.tokens_generated = (
                            usage_tokens if usage_tokens is not None else chunk_count
                        )
                        yield str(text)

        stats.tokens_generated = usage_tokens if usage_tokens is not None else chunk_count

    async def aclose(self) -> None:
        """Close the underlying async HTTP client."""
        await self.client.aclose()


def create_backend(settings: Settings) -> InferenceBackend:
    """Instantiate the configured inference backend from environment settings."""
    if settings.backend == "hf":
        return HFBaselineBackend(
            model_name=settings.model_name,
            dtype_name=settings.dtype,
            device_name=settings.device,
        )
    if settings.backend == "llamacpp":
        return LlamaCppBackend(
            base_url=settings.llamacpp_url,
            model_name=settings.model_name,
        )
    if settings.backend == "vllm":
        return VLLMBackend(
            base_url=settings.vllm_url,
            model_name=settings.model_name,
            dtype_name=settings.dtype,
        )
    raise ValueError(f"Unsupported backend: {settings.backend}")
