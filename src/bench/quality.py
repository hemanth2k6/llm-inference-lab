"""Quality evaluation harness: HF teacher-forcing perplexity and exact-match QA scoring."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random

import httpx
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.bench.load_test import _extract_token_text
from src.serve.backends import resolve_device, resolve_dtype


DEFAULT_SEED = 42
DEFAULT_PROMPT_TEMPLATE = "Question: {question}\nAnswer:"


@dataclass(frozen=True)
class QualityReport:
    """Quality metrics reported for a single serving configuration."""

    config_name: str
    perplexity: float | None
    exact_match: float | None
    exact_match_correct: int
    exact_match_total: int
    seed: int
    temperature: float


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Fix Python and PyTorch RNG seeds for reproducible evaluation."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_perplexity(
    model_name: str,
    dtype_name: str,
    device_name: str,
    text_file: Path,
    max_length: int = 512,
    stride: int = 256,
    seed: int = DEFAULT_SEED,
) -> float:
    """Compute strided teacher-forcing perplexity on a fixed text file using HF."""
    if not text_file.exists():
        raise FileNotFoundError(f"Perplexity text file not found: {text_file}")

    text = text_file.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Perplexity text file is empty: {text_file}")

    set_seed(seed)
    device = resolve_device(device_name)
    torch_dtype = resolve_dtype(dtype_name)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
    ).to(device)
    model.eval()

    encodings = tokenizer(text, return_tensors="pt")
    input_ids_all = encodings.input_ids
    seq_len = input_ids_all.size(1)
    if seq_len < 2:
        raise ValueError("Perplexity text must tokenize to at least 2 tokens.")

    total_nll = 0.0
    total_target_tokens = 0
    prev_end_loc = 0

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        input_ids = input_ids_all[:, begin_loc:end_loc].to(device)
        target_ids = input_ids.clone()
        # Mask overlapping context tokens so each token's loss is counted once.
        target_ids[:, :-trg_len] = -100

        # Causal LM loss shifts labels left by 1 internally.
        num_valid = int((target_ids[:, 1:] != -100).sum().item())
        if num_valid == 0:
            prev_end_loc = end_loc
            if end_loc == seq_len:
                break
            continue

        with torch.inference_mode():
            outputs = model(input_ids, labels=target_ids)
            total_nll += float(outputs.loss.item()) * num_valid
            total_target_tokens += num_valid

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    return round(math.exp(total_nll / total_target_tokens), 4)


def load_qa_jsonl(qa_file: Path) -> list[dict[str, str]]:
    """Load a JSONL dataset of {"question": ..., "answer": ...} records."""
    if not qa_file.exists():
        raise FileNotFoundError(f"QA JSONL file not found: {qa_file}")

    items: list[dict[str, str]] = []
    with qa_file.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "question" not in obj or "answer" not in obj:
                raise ValueError(f"Line {line_no} in {qa_file} must have 'question' and 'answer'")
            items.append({"question": str(obj["question"]), "answer": str(obj["answer"])})

    if not items:
        raise ValueError(f"No QA pairs found in {qa_file}")
    return items


def normalize_answer(text: str) -> str:
    """Normalize model output and reference answer for deterministic exact-match."""
    first_line = next((ln for ln in text.strip().splitlines() if ln.strip()), "")
    return " ".join(first_line.strip().lower().split())


def _query_sse_completion(
    client: httpx.Client,
    url: str,
    prompt: str,
    max_tokens: int,
) -> str:
    """Send one deterministic (temperature=0) SSE request and assemble the text response."""
    payload = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    chunks: list[str] = []
    current_event: str | None = None

    with client.stream("POST", url, json=payload) as response:
        response.raise_for_status()
        for raw_line in response.iter_lines():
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
                raise RuntimeError(str(data.get("detail", "Server returned error event")))
            if current_event == "done":
                continue

            token_text = _extract_token_text(data)
            if token_text:
                chunks.append(token_text)

    return "".join(chunks)


def evaluate_exact_match(
    url: str,
    qa_file: Path,
    max_tokens: int = 64,
    seed: int = DEFAULT_SEED,
    prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
) -> tuple[float, int, int]:
    """Run exact-match evaluation against the serving endpoint with temperature=0."""
    set_seed(seed)
    items = load_qa_jsonl(qa_file)

    correct = 0
    timeout = httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=120.0)
    with httpx.Client(timeout=timeout) as client:
        # Warm up 1 request before scoring.
        _query_sse_completion(
            client=client,
            url=url,
            prompt=prompt_template.format(question=items[0]["question"]),
            max_tokens=max_tokens,
        )

        for item in items:
            prompt = prompt_template.format(question=item["question"])
            prediction = _query_sse_completion(
                client=client,
                url=url,
                prompt=prompt,
                max_tokens=max_tokens,
            )
            if normalize_answer(prediction) == normalize_answer(item["answer"]):
                correct += 1

    total = len(items)
    score = round(correct / total, 4)
    return score, correct, total


def run_quality_eval(
    config_name: str,
    url: str | None = None,
    qa_file: Path | None = None,
    qa_max_tokens: int = 64,
    ppl_file: Path | None = None,
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    dtype_name: str = "float16",
    device_name: str = "auto",
    seed: int = DEFAULT_SEED,
) -> QualityReport:
    """Run configured quality checks (perplexity and/or exact-match) and return a report."""
    perplexity: float | None = None
    if ppl_file is not None:
        perplexity = compute_perplexity(
            model_name=model_name,
            dtype_name=dtype_name,
            device_name=device_name,
            text_file=ppl_file,
            seed=seed,
        )

    exact_match: float | None = None
    correct = 0
    total = 0
    if qa_file is not None:
        if not url:
            raise ValueError("--url is required when --qa-file is provided")
        exact_match, correct, total = evaluate_exact_match(
            url=url,
            qa_file=qa_file,
            max_tokens=qa_max_tokens,
            seed=seed,
        )

    return QualityReport(
        config_name=config_name,
        perplexity=perplexity,
        exact_match=exact_match,
        exact_match_correct=correct,
        exact_match_total=total,
        seed=seed,
        temperature=0.0,
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for standalone quality evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate model perplexity (HF) and exact-match QA accuracy against an endpoint."
    )
    parser.add_argument("--config-name", required=True, help="Config identifier.")
    parser.add_argument("--url", default=None, help="Serving endpoint POST /generate URL for QA.")
    parser.add_argument("--qa-file", type=Path, default=None, help="Path to {question, answer} JSONL.")
    parser.add_argument("--qa-max-tokens", type=int, default=64, help="Max tokens per QA answer.")
    parser.add_argument("--ppl-file", type=Path, default=None, help="Path to fixed text file for PPL.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct", help="HF model name for PPL.")
    parser.add_argument("--dtype", default="float16", help="HF model dtype for PPL.")
    parser.add_argument("--device", default="auto", help="Device for HF PPL (auto, cuda, cpu).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Fixed RNG seed.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    report = run_quality_eval(
        config_name=args.config_name,
        url=args.url,
        qa_file=args.qa_file,
        qa_max_tokens=args.qa_max_tokens,
        ppl_file=args.ppl_file,
        model_name=args.model_name,
        dtype_name=args.dtype,
        device_name=args.device,
        seed=args.seed,
    )
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
