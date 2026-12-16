"""Inference backend adapters for Hugging Face FP16, llama.cpp GGUF, and vLLM."""

from collections.abc import Iterator
from dataclasses import dataclass
import queue
import threading
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)
from transformers.generation.streamers import BaseStreamer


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


class _TokenIdStreamer(BaseStreamer):
    """Push each generated token ID onto a queue immediately without word buffering."""

    def __init__(self) -> None:
        self.queue: queue.Queue[int | None] = queue.Queue()
        self._prompt_seen = False

    def put(self, value: torch.Tensor) -> None:
        # model.generate invokes put() once with the full prompt before decoding starts.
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

    def stream_tokens(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        stats: GenerationStats,
        stop_event: threading.Event,
    ) -> Iterator[str]:
        """Run greedy or sampled generation in a worker thread and yield text deltas per token."""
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
                # Hold incomplete multi-byte UTF-8 sequences until the following token completes them.
                if decoded.endswith("\ufffd"):
                    continue

                delta = decoded[emitted_len:]
                if delta:
                    emitted_len = len(decoded)
                    yield delta

            # Flush any trailing text if generation ended right after a partial sequence.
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
