from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.evaluate import compute_ndcg

LOGGER = logging.getLogger(__name__)


def load_base_model(model_name: str, device: torch.device) -> tuple[Any, Any]:
    """Load the scalar MiniLM cross encoder and its tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1)
    model.to(device)
    return model, tokenizer


def apply_lora(model: Any, lora_config_dict: dict[str, Any]) -> Any:
    """Wrap a cross encoder with trainable LoRA adapters."""
    rank = int(lora_config_dict["r"])
    config = LoraConfig(task_type=TaskType.SEQ_CLS, r=rank, lora_alpha=rank * int(lora_config_dict["alpha_mult"]),
                        target_modules=lora_config_dict["target_modules"], lora_dropout=float(lora_config_dict["dropout"]),
                        bias=lora_config_dict["bias"], inference_mode=False)
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


class CrossEncoderDataset(Dataset):
    """Tokenized query-passage pairs for binary relevance training."""
    def __init__(self, examples: list[dict[str, Any]], tokenizer: Any, max_length: int = 512) -> None:
        """Initialize the dataset from examples and a tokenizer."""
        self.examples, self.tokenizer, self.max_length = examples, tokenizer, max_length

    def __len__(self) -> int:
        """Return the number of query-passage examples."""
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Tokenize and return one labeled example."""
        example = self.examples[idx]
        encoded = self.tokenizer(example["query_text"], example["passage_text"], truncation=True, max_length=self.max_length,
                                 padding="max_length", return_tensors="pt")
        item = {key: value.squeeze(0) for key, value in encoded.items() if key in {"input_ids", "attention_mask", "token_type_ids"}}
        item["label"] = torch.tensor(float(example["label"]), dtype=torch.float32)
        return item


def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack tokenized training examples into batch tensors."""
    keys = set.intersection(*(set(item) for item in batch))
    return {key: torch.stack([item[key] for item in batch]) for key in keys}


def _score_results(model: Any, tokenizer: Any, candidates: dict[str, list[tuple[str, float]]], queries: dict[str, str], corpus: dict[str, dict[str, str]], device: torch.device, max_length: int) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    model.eval()
    with torch.no_grad():
        for qid, hits in candidates.items():
            if qid not in queries:
                continue
            valid = [(pid, f"{corpus[pid].get('title', '')} {corpus[pid].get('text', '')}".strip()) for pid, _ in hits if pid and pid in corpus]
            scored: dict[str, float] = {}
            for offset in range(0, len(valid), 64):
                batch = valid[offset:offset + 64]
                encoded = tokenizer([queries[qid]] * len(batch), [text for _, text in batch], truncation=True,
                                    max_length=max_length, padding=True, return_tensors="pt").to(device)
                logits = model(**encoded).logits.reshape(-1)
                for (pid, _), score in zip(batch, torch.sigmoid(logits).cpu().tolist()):
                    scored[pid] = float(score)
            results[qid] = scored
    return results


def validate(model: Any, tokenizer: Any, val_candidates: dict[str, list[tuple[str, float]]], val_qrels: dict[str, dict[str, int]], cfg: dict[str, Any], val_queries: dict[str, str], corpus: dict[str, dict[str, str]], device: torch.device) -> float:
    """Score the held-out validation candidates and return nDCG@10."""
    results = _score_results(model, tokenizer, val_candidates, val_queries, corpus, device, int(cfg.get("max_length", 512)))
    return compute_ndcg(results, val_qrels, 10)


def save_checkpoint(model: Any, checkpoint_dir: str | Path, metadata: dict[str, Any] | None = None) -> None:
    """Save model weights and optional experiment metadata."""
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    if metadata is not None:
        import json
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_checkpoint(model: Any, checkpoint_dir: str | Path) -> Any:
    """Load a saved full model or adapter checkpoint into an existing model."""
    from peft import PeftModel
    directory = Path(checkpoint_dir)
    if (directory / "adapter_config.json").exists():
        if isinstance(model, PeftModel):
            # The model already has its LoRA layers. Restore their saved weights
            # in place instead of wrapping the PeftModel in another PeftModel.
            from peft import set_peft_model_state_dict
            from peft.utils.save_and_load import load_peft_weights

            adapter_weights = load_peft_weights(str(directory), device="cpu")
            set_peft_model_state_dict(model, adapter_weights, adapter_name="default")
            return model
        return PeftModel.from_pretrained(model, directory)
    loaded = AutoModelForSequenceClassification.from_pretrained(directory)
    model.load_state_dict(loaded.state_dict())
    return model


def train_one_model(model: Any, tokenizer: Any, train_examples: list[dict[str, Any]], val_candidates: dict[str, list[tuple[str, float]]], val_qrels: dict[str, dict[str, int]], cfg: dict[str, Any], checkpoint_dir: str | Path, val_queries: dict[str, str], corpus: dict[str, dict[str, str]], device: torch.device, seed: int = 42) -> dict[str, Any]:
    """Train one cross encoder with validation-based checkpointing and early stopping."""
    if not train_examples:
        raise ValueError("No training examples were generated; check train qrels and BM25 candidates.")
    loader = DataLoader(CrossEncoderDataset(train_examples, tokenizer, int(cfg.get("max_length", 512))), batch_size=int(cfg["batch_size"]), shuffle=True, num_workers=0, collate_fn=collate_fn, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    epochs = int(cfg["max_epochs"])
    total_steps = epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * float(cfg["warmup_ratio"])), total_steps)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best_val, best_epoch, stale = -1.0, 0, 0
    history: list[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_idx, batch in enumerate(loader, start=1):
            labels = batch.pop("label").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch).logits.reshape(-1)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
            if batch_idx % 50 == 0:
                LOGGER.info("Epoch %d batch %d loss %.4f", epoch, batch_idx, total_loss / batch_idx)
        average_loss = total_loss / len(loader)
        history.append(average_loss)
        val_ndcg = validate(model, tokenizer, val_candidates, val_qrels, cfg, val_queries, corpus, device)
        LOGGER.info("Epoch %d train_loss=%.4f val_nDCG@10=%.4f", epoch, average_loss, val_ndcg)
        if val_ndcg > best_val:
            best_val, best_epoch, stale = val_ndcg, epoch, 0
            save_checkpoint(model, checkpoint_dir, {"best_val_ndcg": best_val, "best_epoch": epoch})
        else:
            stale += 1
        if stale >= int(cfg["patience"]):
            break
    model = load_checkpoint(model, checkpoint_dir)
    return {"best_val_ndcg": best_val, "best_epoch": best_epoch, "train_loss_history": history, "model": model}


def score_candidates(model: Any, tokenizer: Any, candidates: dict[str, list[tuple[str, float]]], queries: dict[str, str], corpus: dict[str, dict[str, str]], device: torch.device, max_length: int = 512) -> dict[str, dict[str, float]]:
    """Score each retrieved passage with the trained cross encoder."""
    return _score_results(model, tokenizer, candidates, queries, corpus, device, max_length)
