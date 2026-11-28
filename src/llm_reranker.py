from __future__ import annotations

import logging
import re
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LOGGER = logging.getLogger(__name__)


def load_llm_reranker(model_name: str, device: str, dtype: str) -> tuple[Any, Any]:
    """Load a local HuggingFace listwise reranker and tokenizer."""
    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(dtype, torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype, device_map=device)
    model.eval()
    return model, tokenizer


def generate_ranking(prompt: str, model: Any, tokenizer: Any, max_new_tokens: int) -> str:
    """Generate a deterministic listwise ranking string from the local model."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(model.device)
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=1.0,
                                    pad_token_id=tokenizer.eos_token_id)
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def _format_passages(passages: list[str]) -> str:
    """Format passages with numbered identifiers and compact word truncation."""
    return "\n\n".join(f"[{idx}] { ' '.join(text.split()[:100])}" for idx, text in enumerate(passages, start=1))


def build_zeroshot_prompt(query: str, passages: list[str]) -> str:
    """Build a RankGPT-style zero-shot listwise ranking prompt."""
    n = len(passages)
    return (f"I will provide you with {n} passages, each indicated by number identifier [].\n"
            f"Rank the passages based on their relevance to the search query: {query}.\n\n"
            f"{_format_passages(passages)}\n\nSearch Query: {query}\n"
            f"Rank the {n} passages above based on their relevance to the search query. The passages should be listed in descending order using identifiers, and the most relevant passages should be listed first. The output format should be [] > [], e.g., [1] > [2]. Only respond with the ranking, do not say any word or explain.")


def build_fewshot_prompt(query: str, passages: list[str], fewshot_examples: list[dict[str, Any]]) -> str:
    """Build a listwise ranking prompt prefixed with labeled FiQA examples."""
    examples = []
    for example in fewshot_examples:
        examples.append(f"Example query: {example['query']}\n{_format_passages(example['passages'])}\nCorrect ranking: {example['ranking']}")
    prefix = "\n\n".join(examples)
    return f"{prefix}\n\n{build_zeroshot_prompt(query, passages)}" if prefix else build_zeroshot_prompt(query, passages)


def parse_ranking_response(response_text: str, num_passages: int) -> list[int]:
    """Parse a generated ranking or safely fall back to the input order."""
    found = [int(value) for value in re.findall(r"\[(\d+)\]", response_text)]
    valid = all(1 <= value <= num_passages for value in found) and len(set(found)) == len(found) and len(found) == num_passages
    if not valid:
        LOGGER.warning("Invalid listwise ranking response %r; using original passage order", response_text)
        return list(range(1, num_passages + 1))
    return found


def sliding_window_rerank(query: str, candidates: list[tuple[str, float]], passages_by_id: dict[str, str], model: Any, tokenizer: Any, window_size: int, step_size: int, max_new_tokens: int, fewshot_examples: list[dict[str, Any]] | None = None) -> list[tuple[str, float]]:
    """Rerank candidates using deterministic RankGPT-style sliding windows."""
    ranked = [(pid, score) for pid, score in candidates if pid]
    if not ranked:
        return []
    window_size = max(1, min(window_size, len(ranked)))
    step_size = max(1, step_size)
    start = len(ranked) - window_size
    while True:
        window = ranked[start:start + window_size]
        texts = [passages_by_id.get(pid, "") for pid, _ in window]
        prompt = build_fewshot_prompt(query, texts, fewshot_examples or []) if fewshot_examples is not None else build_zeroshot_prompt(query, texts)
        response = generate_ranking(prompt, model, tokenizer, max_new_tokens)
        order = parse_ranking_response(response, len(window))
        ranked[start:start + window_size] = [window[index - 1] for index in order]
        if start == 0:
            break
        start = max(0, start - step_size)
    n = len(ranked)
    return [(pid, float(n - index)) for index, (pid, _) in enumerate(ranked)]
