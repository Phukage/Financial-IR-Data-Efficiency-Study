from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

from beir import util
from beir.datasets.data_loader import GenericDataLoader

from src.utils import load_pickle, save_pickle

LOGGER = logging.getLogger(__name__)


def _normalize_qrels(qrels: dict[str, dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Convert relevance labels from dataset loaders to integers."""
    try:
        return {qid: {pid: int(score) for pid, score in judgments.items()}
                for qid, judgments in qrels.items()}
    except (TypeError, ValueError) as error:
        raise ValueError("FiQA qrels contain a relevance label that is not an integer.") from error


def download_fiqa(data_dir: str) -> tuple[dict[str, dict[str, str]], dict[str, str], dict[str, dict[str, int]]]:
    """Download FiQA if needed and return its training corpus, queries, and qrels."""
    url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
    data_path = util.download_and_unzip(url, data_dir)
    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split="train")
    return corpus, queries, _normalize_qrels(qrels)


def load_test_set(data_dir: str) -> tuple[dict[str, dict[str, str]], dict[str, str], dict[str, dict[str, int]]]:
    """Load the FiQA test split without mixing it with training judgments."""
    path = Path(data_dir)
    if not (path / "corpus.jsonl").exists() and (path / "fiqa" / "corpus.jsonl").exists():
        path = path / "fiqa"
    if not path.exists():
        raise FileNotFoundError(f"FiQA data not found at {path.resolve()}.\nRun: python run_bm25.py --config config.yaml")
    corpus, queries, qrels = GenericDataLoader(data_folder=str(path)).load(split="test")
    return corpus, queries, _normalize_qrels(qrels)


def split_train_val(qrels_train: dict[str, dict[str, int]], val_fraction: float = 0.10, seed: int = 42) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """Split query judgments into deterministic train and validation sets."""
    qrels_train = _normalize_qrels(qrels_train)
    qids = list(qrels_train)
    random.Random(seed).shuffle(qids)
    n_val = int(len(qids) * val_fraction)
    val_ids = set(qids[:n_val])
    return ({qid: qrels_train[qid] for qid in qrels_train if qid not in val_ids},
            {qid: qrels_train[qid] for qid in qrels_train if qid in val_ids})


def subsample_qrels(qrels: dict[str, dict[str, int]], n: int | str, seed: int) -> dict[str, dict[str, int]]:
    """Select a reproducible, positive-query-stratified subset of judgments."""
    qrels = _normalize_qrels(qrels)
    if n == "all" or int(n) >= len(qrels):
        return dict(qrels)
    count = max(0, int(n))
    qids = sorted(qrels, key=lambda qid: sum(score > 0 for score in qrels[qid].values()), reverse=True)
    random.Random(seed).shuffle(qids)
    selected = [qid for qid in qids if any(score > 0 for score in qrels[qid].values())][:count]
    return {qid: qrels[qid] for qid in selected}


def build_training_examples(qrels: dict[str, dict[str, int]], corpus: dict[str, dict[str, str]], candidates: dict[str, list[tuple[str, float]]], n_neg: int = 4, seed: int = 42, queries: dict[str, str] | None = None, all_qrels: dict[str, dict[str, int]] | None = None) -> list[dict[str, Any]]:
    """Build positive and hard-negative query-passage training examples."""
    qrels = _normalize_qrels(qrels)
    all_qrels = _normalize_qrels(all_qrels) if all_qrels is not None else None
    rng = random.Random(seed)
    queries = queries or {}
    globally_positive = {pid for judgments in (all_qrels or qrels).values() for pid, score in judgments.items() if score > 0}
    examples: list[dict[str, Any]] = []
    for qid, judgments in qrels.items():
        if qid not in queries:
            continue
        positives = [pid for pid, score in judgments.items() if score > 0 and pid in corpus]
        negatives = [pid for pid, _ in candidates.get(qid, []) if pid and pid not in judgments and pid not in globally_positive and pid in corpus]
        for pid in positives:
            examples.append({"query_id": qid, "query_text": queries[qid], "passage_id": pid,
                             "passage_text": f"{corpus[pid].get('title', '')} {corpus[pid].get('text', '')}".strip(), "label": 1})
        for pid in rng.sample(negatives, min(n_neg * max(1, len(positives)), len(negatives))):
            examples.append({"query_id": qid, "query_text": queries[qid], "passage_id": pid,
                             "passage_text": f"{corpus[pid].get('title', '')} {corpus[pid].get('text', '')}".strip(), "label": 0})
    rng.shuffle(examples)
    return examples


def save_subset(qrels_subset: dict[str, dict[str, int]], path: str) -> None:
    """Save a qrels subset using pickle protocol 4."""
    save_pickle(qrels_subset, path)


def load_subset(path: str) -> dict[str, dict[str, int]]:
    """Load a qrels subset and explain how to generate it if missing."""
    return load_pickle(path, "python run_finetune.py --config config.yaml")
