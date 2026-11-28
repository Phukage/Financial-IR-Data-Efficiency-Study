from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from pathlib import Path

from pyserini.search.lucene import LuceneSearcher
from tqdm import tqdm

from src.utils import load_pickle, save_pickle

LOGGER = logging.getLogger(__name__)


def index_corpus(corpus: dict[str, dict[str, str]], index_dir: str, threads: int = 16, temp_dir: str = "data/fiqa/pyserini_corpus") -> None:
    """Build a local Lucene index from BEIR corpus documents."""
    index_path, input_path = Path(index_dir), Path(temp_dir)
    if any(index_path.glob("segments*")):
        LOGGER.info("Lucene index already exists at %s; skipping", index_path)
        return
    input_path.mkdir(parents=True, exist_ok=True)
    jsonl = input_path / "corpus.jsonl"
    with jsonl.open("w", encoding="utf-8") as handle:
        for pid, document in corpus.items():
            contents = f"{document.get('title', '')} {document.get('text', '')}".strip()
            handle.write(json.dumps({"id": pid, "contents": contents}, ensure_ascii=False) + "\n")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "pyserini.index.lucene", "--collection", "JsonCollection", "--input", str(input_path),
               "--index", str(index_path), "--generator", "DefaultLuceneDocumentGenerator", "--threads", str(threads),
               "--storePositions", "--storeDocvectors", "--storeRaw"]
    subprocess.run(command, check=True)


def retrieve_bm25(queries: dict[str, str], index_dir: str, top_k: int = 100) -> dict[str, list[tuple[str, float]]]:
    """Retrieve a fixed-size BM25 candidate list for every query."""
    searcher = LuceneSearcher(index_dir)
    searcher.set_bm25(k1=0.9, b=0.4)
    started = time.time()
    results: dict[str, list[tuple[str, float]]] = {}
    for qid, query in tqdm(queries.items(), desc="BM25 retrieval"):
        hits = [(hit.docid, float(hit.score)) for hit in searcher.search(query, k=top_k)]
        hits.sort(key=lambda pair: pair[1], reverse=True)
        hits.extend([("", float("-inf"))] * (top_k - len(hits)))
        results[qid] = hits[:top_k]
    LOGGER.info("Retrieved %d queries in %.1f seconds", len(results), time.time() - started)
    return results


def load_candidates(path: str) -> dict[str, dict[str, list[tuple[str, float]]]]:
    """Load the saved train and test candidate pools."""
    return load_pickle(path, "python run_bm25.py --config config.yaml")


def save_candidates(candidates: dict, path: str) -> None:
    """Save candidate pools with pickle protocol 4."""
    save_pickle(candidates, path)
